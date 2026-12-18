import asyncio
import unittest
from unittest.mock import patch

from app.main import handle_message
from app.schemas import IncomingMessage
from app.services.access import assert_internal_secret, is_blocked_user
from app.state.session import Session
from app.tools.cart_tools import cart_add_combo, cart_add_item


class TestAccessControls(unittest.TestCase):
    def test_local_development_allows_the_default_internal_secret(self):
        self.assertEqual(
            assert_internal_secret("pizza-internal-dev-secret", "development"),
            "pizza-internal-dev-secret",
        )

    def test_production_refuses_the_default_internal_secret(self):
        with self.assertRaises(RuntimeError):
            assert_internal_secret("pizza-internal-dev-secret", "production")
        with self.assertRaises(RuntimeError):
            assert_internal_secret("", "production")
        self.assertEqual(
            assert_internal_secret("unique-production-secret", "production"),
            "unique-production-secret",
        )

    def test_blocked_user_ids_are_read_from_settings(self):
        with patch("app.services.access.settings.BLOCKED_USER_IDS", "94770000099, 94770000098"):
            self.assertTrue(is_blocked_user("94770000099"))
            self.assertFalse(is_blocked_user("94770000001"))

    def test_blocked_user_never_reaches_the_orchestrator(self):
        msg = IncomingMessage(
            user_id="94770000099",
            type="text",
            content="I want a pizza",
            push_name="Blocked",
        )
        with patch("app.main.is_blocked_user", return_value=True), patch(
            "app.main.orchestrator.handle_message"
        ) as handle:
            reply = asyncio.run(handle_message(msg))
        handle.assert_not_called()
        self.assertIn("cannot use this ordering chat", reply.reply_text)

    def test_cart_rejects_a_new_line_after_the_line_cap(self):
        session = Session(user_id="cart_cap_user")
        with patch("app.tools.cart_tools.settings.MAX_CART_LINES", 2):
            first = cart_add_item(session, item_id="pz_margherita", size="personal", notes="one")
            second = cart_add_item(session, item_id="pz_margherita", size="personal", notes="two")
            third = cart_add_item(session, item_id="pz_margherita", size="personal", notes="three")
            merged = cart_add_item(session, item_id="pz_margherita", size="personal", notes="one")
        self.assertTrue(first["ok"])
        self.assertTrue(second["ok"])
        self.assertFalse(third["ok"])
        self.assertEqual(third["error"], "CART_LINE_LIMIT")
        self.assertTrue(merged["ok"])
        self.assertEqual(len(session.cart), 2)

    def test_combo_add_respects_the_same_line_cap(self):
        session = Session(user_id="combo_cap_user")
        cart_add_item(session, item_id="pz_margherita", size="personal", notes="starter")
        with patch("app.tools.cart_tools.settings.MAX_CART_LINES", 1):
            result = cart_add_combo(
                session,
                combo_id="cb_family",
                choices={
                    "large_pizza": "pz_supreme",
                    "medium_pizza": "pz_margherita",
                    "side": "sd_garlic_bread",
                    "beverage": "bv_soft_drink_1500",
                },
            )
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "CART_LINE_LIMIT")
        self.assertEqual(len(session.cart), 1)


if __name__ == "__main__":
    unittest.main()
