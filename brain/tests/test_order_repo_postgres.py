import tempfile
import threading
import unittest
from pathlib import Path

from app.db.models import OrderStatus
from app.db.order_repo import OrderRepo
from app.services import clock


class TestOrderRepoPostgres(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="orders_pg_"))
        self.orders = OrderRepo(db_path=self.tmp_dir / "isolated.db")
        clock.set_clock("2026-11-10T18:00:00+05:30")

    def tearDown(self):
        clock.reset_clock()
        self.orders.drop_isolated_schema()

    def test_migrations_create_order_tables(self):
        with self.orders._connect() as conn:
            row = conn.execute(
                "SELECT version FROM schema_migrations WHERE version = %s",
                ("001_orders",),
            ).fetchone()
            tables = {
                item["tablename"]
                for item in conn.execute(
                    "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
                ).fetchall()
            }
        self.assertIsNotNone(row)
        self.assertTrue(
            {"customers", "orders", "order_items", "handoffs", "message_logs"}.issubset(tables)
        )

    def test_order_contract_round_trip(self):
        created = self.orders.create_order(
            user_id="94770001111",
            branch_id="nugegoda",
            fulfilment="delivery",
            subtotal=3990,
            delivery_fee=0,
            discount=0,
            total=3990,
            items=[
                {
                    "item_id": "pz_supreme",
                    "name": "Supreme",
                    "size": "large",
                    "qty": 1,
                    "unit_price": 3990,
                    "line_total": 3990,
                }
            ],
            address="Delkanda, Nugegoda",
            lat=6.87,
            lng=79.89,
            push_name="Kasun",
        )
        loaded = self.orders.get_order_by_no(created.order_no)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.total, 3990)
        self.assertEqual(loaded.items[0].item_id, "pz_supreme")
        self.assertEqual(self.orders.list_orders_for_user("94770001111")[0].order_no, created.order_no)

        updated = self.orders.update_order_status(created.order_no, OrderStatus.PREPARING)
        self.assertEqual(updated.status, OrderStatus.PREPARING)
        self.assertEqual(self.orders.list_recent_orders(branch_id="nugegoda", limit=1)[0].order_no, created.order_no)

    def test_forget_customer_redacts_order_address(self):
        created = self.orders.create_order(
            user_id="94770002222",
            branch_id="colombo07",
            fulfilment="delivery",
            subtotal=2000,
            delivery_fee=0,
            discount=0,
            total=2000,
            items=[
                {
                    "item_id": "pz_margherita",
                    "name": "Margherita",
                    "size": "medium",
                    "qty": 1,
                    "unit_price": 2000,
                    "line_total": 2000,
                }
            ],
            address="Ward Place",
            lat=6.91,
            lng=79.86,
            push_name="Nimal",
        )
        result = self.orders.forget_customer("94770002222")
        redacted = self.orders.get_order_by_no(created.order_no)
        self.assertEqual(result["anonymized_orders"], 1)
        self.assertTrue(result["customer_anonymized"])
        self.assertEqual(redacted.address, "[REDACTED]")
        self.assertIsNone(redacted.lat)
        self.assertIsNone(redacted.lng)

    def test_customer_push_name_updates_on_repeat_and_conflict(self):
        first = self.orders.get_or_create_customer("94770003333", push_name="Old Name")
        updated = self.orders.get_or_create_customer("94770003333", push_name="New Name")
        self.assertEqual(first.id, updated.id)
        self.assertEqual(updated.push_name, "New Name")

        kept = self.orders.get_or_create_customer("94770003333")
        self.assertEqual(kept.push_name, "New Name")

        names = []
        errors = []

        def _create(name: str) -> None:
            try:
                names.append(self.orders.get_or_create_customer("94770004444", push_name=name).push_name)
            except Exception as exc:  # pragma: no cover - surfaced by the assertion below
                errors.append(exc)

        threads = [
            threading.Thread(target=_create, args=("Race A",)),
            threading.Thread(target=_create, args=("Race B",)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        stored = self.orders.get_or_create_customer("94770004444")
        self.assertIn(stored.push_name, {"Race A", "Race B"})
        with self.orders._connect() as conn:
            count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM customers WHERE user_id = %s",
                ("94770004444",),
            ).fetchone()
        self.assertEqual(int(count["cnt"]), 1)

    def test_concurrent_orders_get_unique_numbers(self):
        created = []
        errors = []

        def _place(index: int) -> None:
            try:
                created.append(
                    self.orders.create_order(
                        user_id=f"concurrent_{index}",
                        branch_id="kandy",
                        fulfilment="pickup",
                        subtotal=1500,
                        delivery_fee=0,
                        discount=0,
                        total=1500,
                        items=[
                            {
                                "item_id": "pz_margherita",
                                "name": "Margherita",
                                "size": "personal",
                                "qty": 1,
                                "unit_price": 1500,
                                "line_total": 1500,
                            }
                        ],
                    )
                )
            except Exception as exc:  # pragma: no cover - surfaced by the assertion below
                errors.append(exc)

        threads = [threading.Thread(target=_place, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        numbers = [order.order_no for order in created]
        self.assertEqual(len(numbers), 8)
        self.assertEqual(len(set(numbers)), 8)

    def test_remote_database_url_is_rejected(self):
        with self.assertRaises(ValueError):
            OrderRepo(database_url="postgresql://pizza_hut@db.example.com:5432/pizza_hut")

    def test_default_backend_is_local_postgres(self):
        from app.config import settings

        self.assertTrue(settings.DATABASE_URL.startswith("postgresql://"))
        self.assertTrue(
            "localhost" in settings.DATABASE_URL or "127.0.0.1" in settings.DATABASE_URL
        )
        repo = OrderRepo()
        with repo._connect() as conn:
            backend = conn.execute("SELECT current_database() AS name").fetchone()
        self.assertEqual(backend["name"], "pizza_hut")


if __name__ == "__main__":
    unittest.main()
