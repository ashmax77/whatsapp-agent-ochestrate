import asyncio
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.agents.escalation_agent import escalation_agent
from app.db.order_repo import OrderRepo
from app.llm.client import LLMResponse
from app.main import get_metrics, handle_message
from app.schemas import IncomingMessage
from app.services import clock
from app.services.metrics import metrics
from app.services.notifier import notifier
from app.state.session import Session
from app.tools.registry import registry


class TestPrometheusObservability(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="metrics_db_"))
        self.orders = OrderRepo(db_path=self.tmp_dir / "test_orders.db")
        clock.set_clock("2026-11-10T18:00:00+05:30")
        notifier.set_transport(lambda jid, text: True)

    def tearDown(self):
        clock.reset_clock()
        notifier.set_transport(None)
        self.orders.drop_isolated_schema()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_metrics_endpoint_exposes_prometheus_request_series(self):
        before = metrics.requests_total.get("/message:200", 0)
        msg = IncomingMessage(
            user_id="metrics_user_request",
            type="text",
            content="What vegetarian pizzas do you have?",
            push_name="Test",
        )
        with patch("app.agents.orchestrator.llm_client.complete") as mock_complete:
            mock_complete.return_value = LLMResponse(
                text="We have Veggie Delight and Margherita.",
                tool_calls=[],
            )
            asyncio.run(handle_message(msg))

        response = get_metrics()
        body = response.body.decode("utf-8")
        self.assertIn("# TYPE pizza_requests_total counter", body)
        self.assertIn('pizza_requests_total{endpoint="/message",status="200"}', body)
        self.assertGreater(metrics.requests_total.get("/message:200", 0), before)
        self.assertIn('pizza_latency_seconds{quantile="0.95"}', body)

    def test_successful_tool_call_increments_prometheus_tool_counter(self):
        before_ok = metrics.tool_calls_total.get("cart.add_item", 0)
        before_errors = metrics.tool_errors_total.get("cart.add_item", 0)
        session = Session(user_id="metrics_user_tool", message_count=1)
        result = registry.call(
            "cart.add_item",
            session,
            {"item_id": "pz_margherita", "size": "personal", "qty": 1},
        )
        self.assertTrue(result["ok"])
        self.assertEqual(metrics.tool_calls_total.get("cart.add_item", 0), before_ok + 1)
        self.assertEqual(metrics.tool_errors_total.get("cart.add_item", 0), before_errors)
        body = metrics.to_prometheus()
        self.assertIn('pizza_tool_calls_total{tool="cart.add_item",status="ok"}', body)

    def test_failed_tool_call_increments_prometheus_tool_error_counter(self):
        before_errors = metrics.tool_errors_total.get("cart.add_item", 0)
        session = Session(user_id="metrics_user_tool_error", message_count=1)
        result = registry.call(
            "cart.add_item",
            session,
            {"item_id": "pz_margherita", "size": "personal", "qty": 0},
        )
        self.assertFalse(result["ok"])
        self.assertEqual(metrics.tool_errors_total.get("cart.add_item", 0), before_errors + 1)
        body = metrics.to_prometheus()
        self.assertIn('pizza_tool_calls_total{tool="cart.add_item",status="error"}', body)

    def test_placed_order_increments_branch_order_counter(self):
        before = metrics.orders_placed_total.get("nugegoda", 0)
        session = Session(user_id="metrics_user_order", message_count=1)
        self.assertTrue(registry.call("cart.add_item", session, {"item_id": "pz_veggie", "size": "medium", "qty": 1})["ok"])
        self.assertTrue(registry.call("cart.add_item", session, {"item_id": "sd_garlic_bread", "size": "regular", "qty": 1})["ok"])
        self.assertTrue(registry.call("delivery.set_address", session, {"address_text": "Delkanda, Nugegoda"})["ok"])
        summary = registry.call("order.show_summary", session)
        self.assertTrue(summary["ok"])
        session.message_count += 1
        placed = registry.call(
            "order.place_order",
            session,
            {"cart_hash": session.summary_hash},
            orders=self.orders,
        )
        self.assertTrue(placed["ok"])
        self.assertEqual(metrics.orders_placed_total.get("nugegoda", 0), before + 1)
        body = metrics.to_prometheus()
        self.assertIn('pizza_orders_placed_total{branch="nugegoda"}', body)

    def test_handoff_increments_reason_counter(self):
        before = metrics.handoffs_total.get("severe_allergy", 0)
        session = Session(user_id="metrics_user_handoff", branch_id="colombo07")
        result = escalation_agent.execute_handoff(
            session=session,
            reason="severe_allergy",
            category="severe_allergy",
            orders=self.orders,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(metrics.handoffs_total.get("severe_allergy", 0), before + 1)
        body = metrics.to_prometheus()
        self.assertIn('pizza_handoffs_total{reason="severe_allergy"}', body)

    def test_json_metrics_include_tool_handoff_and_order_counts(self):
        payload = get_metrics(format="json")
        self.assertIn("tool_calls_total", payload)
        self.assertIn("tool_errors_total", payload)
        self.assertIn("handoffs_total", payload)
        self.assertIn("orders_placed_total", payload)
