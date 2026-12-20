import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.config import settings
from app.llm.client import LLMClient


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _chat_response(text="ok", tool_name=None):
    message = SimpleNamespace(content=text, tool_calls=None)
    if tool_name:
        message.tool_calls = [
            SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(name=tool_name, arguments="{}"),
            )
        ]
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    )


class TestLLMClientGeminiCredentials(unittest.TestCase):
    def setUp(self):
        self.client = LLMClient()

    def test_complete_uses_gemini_key_and_env_model_when_openai_keys_are_absent(self):
        fake_openai = MagicMock()
        fake_openai.chat.completions.create.return_value = _chat_response("pong")

        with patch.object(type(settings), "refresh_from_env", return_value=None), patch.object(
            settings, "OPENAI_API_KEY", ""
        ), patch.object(settings, "CODECRAFT_KEY", ""), patch.object(
            settings, "GEMINI_KEY", "test-gemini-key"
        ), patch.object(
            settings, "OPENAI_BASE_URL", "https://codecraftapi.com/v1"
        ), patch.object(
            settings, "SUBAGENT_MODEL", "gemini-3.5-flash-lite"
        ), patch("openai.OpenAI", return_value=fake_openai) as openai_ctor:
            result = self.client.complete(
                system="Reply briefly.",
                messages=[{"role": "user", "content": "ping"}],
                model="gemini-4-hydrogen",
                max_tokens=16,
            )

        openai_ctor.assert_called_once()
        kwargs = openai_ctor.call_args.kwargs
        self.assertEqual(kwargs["api_key"], "test-gemini-key")
        self.assertEqual(kwargs["base_url"], GEMINI_BASE_URL)
        self.assertEqual(kwargs["max_retries"], 0)
        self.assertLessEqual(kwargs["timeout"], 25.0)
        create_kwargs = fake_openai.chat.completions.create.call_args.kwargs
        self.assertEqual(create_kwargs["model"], "gemini-4-hydrogen")
        self.assertEqual(result.text, "pong")
        self.assertEqual(result.model, "gemini-4-hydrogen")

    def test_primary_timeout_falls_back_to_subagent_before_a_second_primary_wait(self):
        fake_openai = MagicMock()
        fake_openai.chat.completions.create.side_effect = [
            TimeoutError("Request timed out."),
            _chat_response("pong"),
        ]

        with patch.object(type(settings), "refresh_from_env", return_value=None), patch.object(
            settings, "OPENAI_API_KEY", ""
        ), patch.object(settings, "CODECRAFT_KEY", ""), patch.object(
            settings, "GEMINI_KEY", "test-gemini-key"
        ), patch.object(
            settings, "SUBAGENT_MODEL", "gemini-3.5-flash-lite"
        ), patch("openai.OpenAI", return_value=fake_openai):
            result = self.client.complete(
                system="Reply briefly.",
                messages=[{"role": "user", "content": "ping"}],
                model="gemini-4-hydrogen",
                max_tokens=16,
            )

        models = [
            call.kwargs["model"]
            for call in fake_openai.chat.completions.create.call_args_list
        ]
        self.assertEqual(models, ["gemini-4-hydrogen", "gemini-3.5-flash-lite"])
        self.assertEqual(result.text, "pong")
        self.assertEqual(result.model, "gemini-3.5-flash-lite")

    def test_complete_raises_when_no_chat_key_is_configured(self):
        with patch.object(type(settings), "refresh_from_env", return_value=None), patch.object(
            settings, "OPENAI_API_KEY", ""
        ), patch.object(settings, "CODECRAFT_KEY", ""), patch.object(
            settings, "GEMINI_KEY", ""
        ):
            with self.assertRaises(RuntimeError) as ctx:
                self.client.complete(
                    system="Reply briefly.",
                    messages=[{"role": "user", "content": "ping"}],
                )
        self.assertIn("No LLM API key", str(ctx.exception))

    def test_openai_key_keeps_the_configured_openai_base_url(self):
        fake_openai = MagicMock()
        fake_openai.chat.completions.create.return_value = _chat_response("ok")

        with patch.object(type(settings), "refresh_from_env", return_value=None), patch.object(
            settings, "OPENAI_API_KEY", "test-openai-key"
        ), patch.object(settings, "CODECRAFT_KEY", ""), patch.object(
            settings, "GEMINI_KEY", "test-gemini-key"
        ), patch.object(
            settings, "OPENAI_BASE_URL", "https://example-openai.test/v1"
        ), patch("openai.OpenAI", return_value=fake_openai) as openai_ctor:
            self.client.complete(
                system="Reply briefly.",
                messages=[{"role": "user", "content": "ping"}],
                model="gpt-test",
            )

        kwargs = openai_ctor.call_args.kwargs
        self.assertEqual(kwargs["api_key"], "test-openai-key")
        self.assertEqual(kwargs["base_url"], "https://example-openai.test/v1")

    def test_embed_uses_gemini_key_and_configured_embedding_model(self):
        fake_openai = MagicMock()
        fake_openai.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])]
        )

        with patch.object(type(settings), "refresh_from_env", return_value=None), patch.object(
            settings, "OPENAI_API_KEY", ""
        ), patch.object(settings, "CODECRAFT_KEY", ""), patch.object(
            settings, "GEMINI_KEY", "test-gemini-key"
        ), patch.object(
            settings, "EMBEDDING_MODEL", "gemini-embedding-2"
        ), patch("openai.OpenAI", return_value=fake_openai) as openai_ctor:
            vector = self.client.embed("margherita")

        kwargs = openai_ctor.call_args.kwargs
        self.assertEqual(kwargs["api_key"], "test-gemini-key")
        self.assertEqual(kwargs["base_url"], GEMINI_BASE_URL)
        embed_kwargs = fake_openai.embeddings.create.call_args.kwargs
        self.assertEqual(embed_kwargs["model"], "gemini-embedding-2")
        self.assertEqual(vector, [0.1, 0.2, 0.3])

    def test_embed_retries_after_a_per_minute_quota_error(self):
        fake_openai = MagicMock()
        fake_openai.embeddings.create.side_effect = [
            RuntimeError(
                "Error code: 429 - Quota exceeded for metric: "
                "generativelanguage.googleapis.com/embed_content_free_tier_requests, "
                "limit: 100. Please retry in 0.01s."
            ),
            SimpleNamespace(data=[SimpleNamespace(embedding=[0.4, 0.5])]),
        ]

        with patch.object(type(settings), "refresh_from_env", return_value=None), patch.object(
            settings, "OPENAI_API_KEY", ""
        ), patch.object(settings, "CODECRAFT_KEY", ""), patch.object(
            settings, "GEMINI_KEY", "test-gemini-key"
        ), patch.object(
            settings, "EMBEDDING_MODEL", "gemini-embedding-2"
        ), patch("openai.OpenAI", return_value=fake_openai), patch(
            "app.llm.client.time.sleep"
        ) as sleep:
            vector = self.client.embed("nugegoda hours")

        self.assertEqual(fake_openai.embeddings.create.call_count, 2)
        sleep.assert_called()
        self.assertEqual(vector, [0.4, 0.5])

    def test_embed_does_not_wait_out_a_daily_quota_error(self):
        fake_openai = MagicMock()
        fake_openai.embeddings.create.side_effect = RuntimeError(
            "Error code: 429 - Quota exceeded for metric: "
            "generativelanguage.googleapis.com/embed_content_free_tier_requests, "
            "limit: 1000, model: gemini-embedding-2. "
            "Embed content requests per day limit exceeded. Please retry in 36000s."
        )

        with patch.object(type(settings), "refresh_from_env", return_value=None), patch.object(
            settings, "OPENAI_API_KEY", ""
        ), patch.object(settings, "CODECRAFT_KEY", ""), patch.object(
            settings, "GEMINI_KEY", "test-gemini-key"
        ), patch("openai.OpenAI", return_value=fake_openai), patch(
            "app.llm.client.time.sleep"
        ) as sleep:
            with self.assertRaises(RuntimeError):
                self.client.embed("nugegoda hours")

        self.assertEqual(fake_openai.embeddings.create.call_count, 1)
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()

