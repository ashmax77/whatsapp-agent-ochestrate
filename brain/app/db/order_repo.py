import hashlib
import json
import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from app.config import settings
from app.db.migrate import apply_migrations
from app.db.models import Customer, Handoff, Order, OrderItem, OrderStatus
from app.services import clock

log = logging.getLogger("brain.order_repo")

LOCAL_DATABASE_HOSTS = {"localhost", "127.0.0.1", "::1", "postgres", "host.docker.internal"}
IMPORT_TABLES = ("customers", "orders", "order_items", "handoffs", "message_logs")


def assert_local_database_url(database_url: str) -> str:
    """Reject any Postgres URL that is not bound to a local host."""
    parsed = urlparse(database_url)
    if parsed.scheme not in {"postgresql", "postgres"}:
        raise ValueError("DATABASE_URL must be a local PostgreSQL URL")
    host = (parsed.hostname or "").lower()
    if host not in LOCAL_DATABASE_HOSTS:
        raise ValueError("DATABASE_URL must point at a local PostgreSQL host")
    return database_url


def schema_for_db_path(db_path: Path) -> str:
    resolved = Path(db_path).resolve()
    if resolved == Path(settings.DB_PATH).resolve():
        return "public"
    digest = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:16]
    return f"iso_{digest}"


class OrderRepo:
    def __init__(self, db_path: Optional[Path] = None, database_url: Optional[str] = None):
        self.db_path = Path(db_path) if db_path else Path(settings.DB_PATH)
        self.database_url = assert_local_database_url(database_url or settings.DATABASE_URL)
        self.init_db()

    def _schema(self) -> str:
        return schema_for_db_path(self.db_path)

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self.database_url, row_factory=dict_row, connect_timeout=5)
        conn.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(self._schema())))
        return conn

    def init_db(self) -> None:
        schema = self._schema()
        with psycopg.connect(self.database_url, row_factory=dict_row, connect_timeout=5) as conn:
            if schema != "public":
                conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
            conn.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
            apply_migrations(conn)
            if schema == "public":
                self._import_sqlite_if_needed(conn)
            conn.commit()

    def drop_isolated_schema(self) -> None:
        schema = self._schema()
        if schema == "public":
            return
        with psycopg.connect(self.database_url, connect_timeout=5) as conn:
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))
            conn.commit()

    def _import_sqlite_if_needed(self, conn: psycopg.Connection) -> None:
        sqlite_path = Path(settings.DB_PATH)
        if not sqlite_path.exists():
            return
        existing = conn.execute("SELECT COUNT(*) AS cnt FROM orders").fetchone()
        if existing and int(existing["cnt"]) > 0:
            return

        source = sqlite3.connect(str(sqlite_path))
        source.row_factory = sqlite3.Row
        try:
            imported = 0
            for table in IMPORT_TABLES:
                rows = source.execute(f"SELECT * FROM {table}").fetchall()
                if not rows:
                    continue
                columns = rows[0].keys()
                column_sql = sql.SQL(", ").join(sql.Identifier(column) for column in columns)
                placeholders = sql.SQL(", ").join(sql.Placeholder() for _ in columns)
                insert = sql.SQL("INSERT INTO {} ({}) VALUES ({}) ON CONFLICT DO NOTHING").format(
                    sql.Identifier(table),
                    column_sql,
                    placeholders,
                )
                for row in rows:
                    conn.execute(insert, tuple(row[column] for column in columns))
                    imported += 1
                conn.execute(
                    sql.SQL(
                        "SELECT setval(pg_get_serial_sequence(%s, 'id'), COALESCE((SELECT MAX(id) FROM {}), 1), true)"
                    ).format(sql.Identifier(table)),
                    (table,),
                )
            if imported:
                log.info("Imported %s rows from %s into local Postgres", imported, sqlite_path)
        finally:
            source.close()

    def get_or_create_customer(self, user_id: str, push_name: Optional[str] = None) -> Customer:
        now_iso = clock.now().isoformat()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM customers WHERE user_id = %s", (user_id,)).fetchone()
            if row:
                if push_name and push_name != row["push_name"]:
                    conn.execute(
                        "UPDATE customers SET push_name = %s WHERE id = %s",
                        (push_name, row["id"]),
                    )
                    conn.commit()
                return Customer(
                    id=row["id"],
                    user_id=row["user_id"],
                    push_name=push_name or row["push_name"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                )

            inserted = conn.execute(
                """
                INSERT INTO customers (user_id, push_name, created_at)
                VALUES (%s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE SET user_id = EXCLUDED.user_id
                RETURNING *
                """,
                (user_id, push_name, now_iso),
            ).fetchone()
            conn.commit()
            return Customer(
                id=inserted["id"],
                user_id=inserted["user_id"],
                push_name=push_name or inserted["push_name"],
                created_at=datetime.fromisoformat(inserted["created_at"]),
            )

    def _next_order_no(self, conn: psycopg.Connection, now_dt: datetime) -> str:
        date_prefix = f"PH-{now_dt.strftime('%Y%m%d')}-"
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (date_prefix,))
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM orders WHERE order_no LIKE %s",
            (f"{date_prefix}%",),
        ).fetchone()
        seq = (int(row["cnt"]) if row else 0) + 1
        return f"{date_prefix}{seq:04d}"

    def create_order(
        self,
        user_id: str,
        branch_id: str,
        fulfilment: str,
        subtotal: int,
        delivery_fee: int,
        discount: int,
        total: int,
        items: List[Dict[str, Any]],
        address: Optional[str] = None,
        lat: Optional[float] = None,
        lng: Optional[float] = None,
        zone_id: Optional[str] = None,
        promo_code: Optional[str] = None,
        push_name: Optional[str] = None,
        now_dt: Optional[datetime] = None,
    ) -> Order:
        current = clock.now(now_dt)
        now_iso = current.isoformat()
        customer = self.get_or_create_customer(user_id, push_name=push_name)

        with self._connect() as conn:
            order_no = self._next_order_no(conn, current)
            inserted = conn.execute(
                """
                INSERT INTO orders (
                    order_no, customer_id, branch_id, fulfilment, address, lat, lng,
                    zone_id, subtotal, delivery_fee, discount, total, promo_code, status, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    order_no,
                    customer.id,
                    branch_id,
                    fulfilment,
                    address,
                    lat,
                    lng,
                    zone_id,
                    int(subtotal),
                    int(delivery_fee),
                    int(discount),
                    int(total),
                    promo_code,
                    OrderStatus.NEW.value,
                    now_iso,
                ),
            ).fetchone()
            order_id = int(inserted["id"])

            saved_items: List[OrderItem] = []
            for item in items:
                combo_json = (
                    json.dumps(item["combo_choices"], sort_keys=True)
                    if item.get("combo_choices")
                    else None
                )
                item_row = conn.execute(
                    """
                    INSERT INTO order_items (
                        order_id, item_id, name_snapshot, size, qty,
                        unit_price, line_total, notes, combo_choices_json
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        order_id,
                        item["item_id"],
                        item["name"],
                        item["size"],
                        int(item["qty"]),
                        int(item["unit_price"]),
                        int(item["line_total"]),
                        item.get("notes"),
                        combo_json,
                    ),
                ).fetchone()
                saved_items.append(
                    OrderItem(
                        id=int(item_row["id"]),
                        order_id=order_id,
                        item_id=item["item_id"],
                        name_snapshot=item["name"],
                        size=item["size"],
                        qty=int(item["qty"]),
                        unit_price=int(item["unit_price"]),
                        line_total=int(item["line_total"]),
                        notes=item.get("notes"),
                        combo_choices_json=combo_json,
                    )
                )
            conn.commit()

        return Order(
            id=order_id,
            order_no=order_no,
            customer_id=customer.id,
            user_id=user_id,
            branch_id=branch_id,
            fulfilment=fulfilment,  # type: ignore
            address=address,
            lat=lat,
            lng=lng,
            zone_id=zone_id,
            subtotal=int(subtotal),
            delivery_fee=int(delivery_fee),
            discount=int(discount),
            total=int(total),
            promo_code=promo_code,
            status=OrderStatus.NEW,
            created_at=current,
            items=saved_items,
        )

    def get_order_by_no(self, order_no: str) -> Optional[Order]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT o.*, c.user_id AS user_id
                FROM orders o
                JOIN customers c ON c.id = o.customer_id
                WHERE o.order_no = %s
                """,
                (order_no.strip().upper(),),
            ).fetchone()
            if not row:
                return None

            item_rows = conn.execute(
                "SELECT * FROM order_items WHERE order_id = %s ORDER BY id ASC",
                (row["id"],),
            ).fetchall()

        items = [
            OrderItem(
                id=ir["id"],
                order_id=ir["order_id"],
                item_id=ir["item_id"],
                name_snapshot=ir["name_snapshot"],
                size=ir["size"],
                qty=ir["qty"],
                unit_price=ir["unit_price"],
                line_total=ir["line_total"],
                notes=ir["notes"],
                combo_choices_json=ir["combo_choices_json"],
            )
            for ir in item_rows
        ]

        return Order(
            id=row["id"],
            order_no=row["order_no"],
            customer_id=row["customer_id"],
            user_id=row["user_id"],
            branch_id=row["branch_id"],
            fulfilment=row["fulfilment"],
            address=row["address"],
            lat=row["lat"],
            lng=row["lng"],
            zone_id=row["zone_id"],
            subtotal=row["subtotal"],
            delivery_fee=row["delivery_fee"],
            discount=row["discount"],
            total=row["total"],
            promo_code=row["promo_code"],
            status=OrderStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            items=items,
        )

    def list_orders_for_user(self, user_id: str) -> List[Order]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT o.order_no
                FROM orders o
                JOIN customers c ON c.id = o.customer_id
                WHERE c.user_id = %s
                ORDER BY o.id DESC
                """,
                (user_id,),
            ).fetchall()
        return [o for r in rows if (o := self.get_order_by_no(r["order_no"])) is not None]

    def update_order_status(self, order_no: str, status: OrderStatus) -> Optional[Order]:
        clean_no = order_no.strip().upper()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE orders SET status = %s WHERE order_no = %s",
                (status.value, clean_no),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_order_by_no(clean_no)

    def list_recent_orders(self, branch_id: Optional[str] = None, limit: int = 10) -> List[Order]:
        with self._connect() as conn:
            if branch_id:
                rows = conn.execute(
                    "SELECT order_no FROM orders WHERE branch_id = %s ORDER BY id DESC LIMIT %s",
                    (branch_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT order_no FROM orders ORDER BY id DESC LIMIT %s",
                    (limit,),
                ).fetchall()
        return [o for r in rows if (o := self.get_order_by_no(r["order_no"])) is not None]

    def create_handoff(
        self,
        user_id: str,
        reason: str,
        branch_id: Optional[str] = None,
        now_dt: Optional[datetime] = None,
    ) -> Handoff:
        current = clock.now(now_dt)
        now_iso = current.isoformat()
        with self._connect() as conn:
            inserted = conn.execute(
                """
                INSERT INTO handoffs (user_id, branch_id, reason, status, created_at)
                VALUES (%s, %s, %s, 'open', %s)
                RETURNING id
                """,
                (user_id, branch_id, reason, now_iso),
            ).fetchone()
            conn.commit()
            handoff_id = int(inserted["id"])

        return Handoff(
            id=handoff_id,
            user_id=user_id,
            branch_id=branch_id,
            reason=reason,
            status="open",
            created_at=current,
            resolved_at=None,
        )

    def resolve_handoffs_for_user(
        self,
        user_id: str,
        now_dt: Optional[datetime] = None,
    ) -> int:
        current = clock.now(now_dt)
        now_iso = current.isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE handoffs
                SET status = 'resolved', resolved_at = %s
                WHERE user_id = %s AND status = 'open'
                """,
                (now_iso, user_id),
            )
            conn.commit()
            return int(cur.rowcount)

    def list_open_handoffs(self, branch_id: Optional[str] = None) -> List[Handoff]:
        with self._connect() as conn:
            if branch_id:
                rows = conn.execute(
                    "SELECT * FROM handoffs WHERE status = 'open' AND branch_id = %s ORDER BY id DESC",
                    (branch_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM handoffs WHERE status = 'open' ORDER BY id DESC"
                ).fetchall()

        return [
            Handoff(
                id=r["id"],
                user_id=r["user_id"],
                branch_id=r["branch_id"],
                reason=r["reason"],
                status=r["status"],
                created_at=datetime.fromisoformat(r["created_at"]),
                resolved_at=datetime.fromisoformat(r["resolved_at"]) if r["resolved_at"] else None,
            )
            for r in rows
        ]

    def forget_customer(self, user_id: str) -> Dict[str, Any]:
        """GDPR / Right-to-be-Forgotten customer data erasure."""
        with self._connect() as conn:
            cur_logs = conn.execute("DELETE FROM message_logs WHERE user_id = %s", (user_id,))
            deleted_logs = cur_logs.rowcount

            cur_handoffs = conn.execute("DELETE FROM handoffs WHERE user_id = %s", (user_id,))
            deleted_handoffs = cur_handoffs.rowcount

            cur_orders = conn.execute(
                """
                UPDATE orders
                SET address = '[REDACTED]', lat = NULL, lng = NULL
                WHERE customer_id IN (SELECT id FROM customers WHERE user_id = %s)
                """,
                (user_id,),
            )
            anonymized_orders = cur_orders.rowcount

            cur_cust = conn.execute(
                "UPDATE customers SET push_name = '[REDACTED]' WHERE user_id = %s",
                (user_id,),
            )
            customer_found = cur_cust.rowcount > 0
            conn.commit()

        return {
            "user_id": user_id,
            "deleted_logs": deleted_logs,
            "deleted_handoffs": deleted_handoffs,
            "anonymized_orders": anonymized_orders,
            "customer_anonymized": customer_found,
        }

    def prune_old_records(self, max_log_age_days: int = 30) -> int:
        """Purges message logs older than max_log_age_days per privacy policy."""
        cutoff = (clock.now() - timedelta(days=max_log_age_days)).isoformat()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM message_logs WHERE created_at < %s", (cutoff,))
            conn.commit()
            return cur.rowcount


order_repo = OrderRepo()
