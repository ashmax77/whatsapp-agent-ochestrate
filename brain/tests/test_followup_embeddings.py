import unittest
from unittest.mock import patch

from app.agents.knowledge_agent import knowledge_agent
from app.rag.embeddings import EmbeddingService
from app.services.menu_repo import menu_repo


MARGHERITA_HISTORY = [
    {"role": "user", "content": "Tell me about Margherita pizza"},
    {"role": "assistant", "content": "Margherita is a classic vegetarian pizza with tomato sauce and mozzarella."},
]

PARAPHRASE_HISTORY = [
    {"role": "user", "content": "Tell me about the pizza with tomato sauce, mozzarella and basil"},
    {"role": "assistant", "content": "That pie uses tomato sauce, mozzarella and basil."},
]


class TestFollowUpEmbeddings(unittest.TestCase):
    def test_named_follow_up_does_not_embed_every_menu_item_over_the_api(self):
        api_calls = []

        def record_api(text):
            api_calls.append(text)
            return [0.0] * 3071 + [1.0]

        with patch.object(knowledge_agent.llm, "complete", side_effect=RuntimeError("llm offline")), patch(
            "app.agents.knowledge_agent.embedding_service.api_available", return_value=True
        ), patch(
            "app.agents.knowledge_agent.embedding_service._embed_api", side_effect=record_api
        ), patch(
            "app.agents.knowledge_agent.embedding_service.embed_text", side_effect=record_api
        ):
            rewritten = knowledge_agent.rewrite_query("Is it spicy?", history=MARGHERITA_HISTORY)

        self.assertIn("Margherita", rewritten)
        self.assertEqual(api_calls, [])

    def test_embed_batch_keeps_one_dimension_when_the_api_fails_mid_batch(self):
        service = EmbeddingService(model_name="gemini-embedding-2")
        calls = {"n": 0}

        def flaky_api(text):
            calls["n"] += 1
            if calls["n"] == 1:
                return [0.0] * 3071 + [1.0]
            raise RuntimeError("embedding api failed")

        with patch.object(service, "api_available", return_value=True), patch.object(
            service, "_embed_api", side_effect=flaky_api
        ):
            vectors = service.embed_batch(["recent chat about margherita", "Margherita pizza tomato"])

        self.assertEqual(len(vectors), 2)
        self.assertEqual(len(vectors[0]), len(vectors[1]))
        self.assertEqual(len(vectors[0]), len(service._fastembed_embed("Margherita pizza tomato")))

    def test_paraphrased_follow_up_still_resolves_when_api_embeddings_fail(self):
        calls = {"n": 0}

        def fail_after_context(text):
            calls["n"] += 1
            if calls["n"] == 1:
                return [0.0] * 3071 + [1.0]
            raise RuntimeError("embedding api failed")

        with patch.object(knowledge_agent.llm, "complete", side_effect=RuntimeError("llm offline")), patch(
            "app.agents.knowledge_agent.embedding_service.api_available", return_value=True
        ), patch(
            "app.agents.knowledge_agent.embedding_service._embed_api", side_effect=fail_after_context
        ):
            rewritten = knowledge_agent._resolve_referents_with_embeddings(
                "Is it spicy?",
                PARAPHRASE_HISTORY,
            )

        self.assertIsNotNone(rewritten)
        self.assertIn("Margherita", rewritten)
        self.assertGreater(len(menu_repo.list_items()) + len(menu_repo.get_all_combos()), 1)


if __name__ == "__main__":
    unittest.main()
