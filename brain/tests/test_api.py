import asyncio
import unittest
from unittest.mock import patch
from app.schemas import IncomingMessage, BrainReply
from app.state.session import get_session
from app.main import handle_message
from app.llm.client import LLMResponse


class TestBrainAPI(unittest.TestCase):
    def test_schemas(self):
        req = IncomingMessage(
            user_id="9470000000",
            type="text",
            content="Hello",
            push_name="Ashen"
        )
        self.assertEqual(req.user_id, "9470000000")
        self.assertEqual(req.content, "Hello")

        res = BrainReply(reply_text="Welcome to Pizza Hut! 🍕")
        self.assertEqual(res.reply_text, "Welcome to Pizza Hut! 🍕")

    def test_session_state(self):
        session = get_session("test_user_123")
        session.add_history("user", "Hello")
        self.assertEqual(len(session.history), 1)
        self.assertEqual(session.history[0]["content"], "Hello")

    def test_handle_message_route(self):
        msg = IncomingMessage(
            user_id="test_user_456",
            type="text",
            content="What are your vegetarian options?",
            push_name="Test"
        )
        with patch("app.agents.orchestrator.llm_client.complete") as mock_complete:
            mock_complete.return_value = LLMResponse(
                text="We have Veggie Supreme and Margherita pizzas!",
                tool_calls=[],
            )
            reply = asyncio.run(handle_message(msg))
            self.assertIsNotNone(reply.reply_text)
            self.assertIn("Veggie", reply.reply_text)

    def test_extended_health_reports_speech_model_readiness(self):
        from app.main import health_extended
        from app.voice.stt import stt_service

        with patch.object(type(stt_service), "model_ready", False):
            body = health_extended()
        self.assertEqual(body["stt"], "not_loaded")
        expected = "healthy" if body["database"] == "connected" else "degraded"
        self.assertEqual(body["status"], expected)

    def test_startup_preloads_the_speech_model(self):
        from app.main import lifespan

        async def _run():
            with patch("app.main.stt_service.preload_model") as preload:
                async with lifespan(None):
                    preload.assert_called_once()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
