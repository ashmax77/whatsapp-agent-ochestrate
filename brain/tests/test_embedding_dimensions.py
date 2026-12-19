import unittest
from unittest.mock import patch

import numpy as np

from app.rag.embeddings import EmbeddingService, FASTEMBED_BACKEND, LOCAL_DIM


class _FakeE5:
    embedding_size = 1024
    output_size = 1024

    def query_embed(self, texts):
        for _ in texts:
            vec = np.zeros(self.output_size, dtype=np.float32)
            vec[0] = 1.0
            yield vec

    def passage_embed(self, texts):
        for _ in texts:
            vec = np.zeros(self.output_size, dtype=np.float32)
            vec[1] = 1.0
            yield vec

    def embed(self, texts):
        yield from self.passage_embed(texts)


def _service_with_e5() -> EmbeddingService:
    service = EmbeddingService(model_name="gemini-embedding-2")
    service._get_fastembed = lambda name=None: _FakeE5()
    return service


class TestEmbeddingDimensions(unittest.TestCase):
    def test_empty_local_vectors_match_e5_dimension(self):
        service = _service_with_e5()
        self.assertEqual(service._fastembed_dim(), 1024)
        self.assertEqual(len(service.embed_with_backend("", FASTEMBED_BACKEND)), 1024)
        with patch.object(service, "api_available", return_value=False):
            self.assertEqual(len(service.embed_text("")), 1024)
            self.assertEqual(len(service.embed_text("Margherita pizza")), 1024)
        self.assertNotEqual(1024, LOCAL_DIM)

    def test_api_batch_pads_empty_text_with_the_api_dimension(self):
        service = _service_with_e5()
        with patch.object(service, "api_available", return_value=True), patch.object(
            service, "_embed_api", return_value=[0.0] * 3071 + [1.0]
        ):
            vectors = service.embed_batch(["", "Margherita pizza"])

        self.assertEqual([len(vec) for vec in vectors], [3072, 3072])

    def test_api_failure_fallback_keeps_empty_and_text_vectors_the_same_size(self):
        service = _service_with_e5()
        calls = {"n": 0}

        def flaky_api(text):
            calls["n"] += 1
            if calls["n"] == 1:
                return [0.0] * 3071 + [1.0]
            raise RuntimeError("embedding api failed")

        with patch.object(service, "api_available", return_value=True), patch.object(
            service, "_embed_api", side_effect=flaky_api
        ):
            vectors = service.embed_batch(["recent chat about margherita", "Margherita pizza", ""])

        self.assertEqual([len(vec) for vec in vectors], [1024, 1024, 1024])

    def test_missing_model_size_still_pads_with_the_model_output_size(self):
        class NoSize(_FakeE5):
            embedding_size = None

        service = EmbeddingService(model_name="gemini-embedding-2")
        service._get_fastembed = lambda name=None: NoSize()
        self.assertEqual(service._fastembed_dim(), 1024)
        with patch.object(service, "api_available", return_value=False):
            self.assertEqual(len(service.embed_batch(["", "Margherita pizza"])[0]), 1024)

    def test_fallback_empty_padding_follows_model_output_when_size_is_missing(self):
        class NoSize(_FakeE5):
            embedding_size = None

        service = EmbeddingService(model_name="gemini-embedding-2")
        service._get_fastembed = lambda name=None: NoSize()
        calls = {"n": 0}

        def flaky_api(text):
            calls["n"] += 1
            if calls["n"] == 1:
                return [0.0] * 3071 + [1.0]
            raise RuntimeError("embedding api failed")

        with patch.object(service, "api_available", return_value=True), patch.object(
            service, "_embed_api", side_effect=flaky_api
        ):
            vectors = service.embed_batch(["recent chat about margherita", "Margherita pizza", ""])

        self.assertEqual([len(vec) for vec in vectors], [1024, 1024, 1024])


if __name__ == "__main__":
    unittest.main()
