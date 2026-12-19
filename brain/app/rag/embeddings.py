import logging
import hashlib
from typing import Dict, List, Optional
import numpy as np
from app.config import settings
from app.rag.text import tokenize

log = logging.getLogger("brain.embeddings")

# Hash fallback only. FastEmbed and API vectors use the active model's own size.
LOCAL_DIM = 384
# Offline index uses a multilingual model. The live Gemini index is unchanged.
FASTEMBED_MODEL_NAME = "intfloat/multilingual-e5-large"
FASTEMBED_BACKEND = f"fastembed:{FASTEMBED_MODEL_NAME}"
HASH_BACKEND = f"local-hash-v2-{LOCAL_DIM}"
LOCAL_BACKEND = FASTEMBED_BACKEND
E5_MODEL_MARKERS = ("e5-", "multilingual-e5")


class EmbeddingService:
    """
    Embeds text with either FastEmbed (state-of-the-art offline ONNX transformer),
    an API model (via OpenAI / proxy), or a deterministic hash fallback.

    The backends produce vectors in different spaces, so an index must always
    be queried with the backend that built it. The backend name is recorded
    in the index manifest (index_info.json) and passed back in here.
    """

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self._api_unavailable = False
        self._api_dim: Optional[int] = None
        self._fastembed_models: Dict[str, object] = {}
        self._fastembed_dims: Dict[str, int] = {}
        self._fastembed_unavailable = False

    @property
    def api_backend(self) -> str:
        return f"api:{self.model_name}"

    def _normalize(self, vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        if norm == 0:
            return vec
        return vec / norm

    def api_available(self) -> bool:
        settings.refresh_from_env()
        has_key = bool(settings.OPENAI_API_KEY or settings.CODECRAFT_KEY or settings.GEMINI_KEY)
        return has_key and not self._api_unavailable

    def _model_name_from_backend(self, backend: str) -> str:
        if backend.startswith("fastembed:"):
            return backend.split(":", 1)[1] or FASTEMBED_MODEL_NAME
        return FASTEMBED_MODEL_NAME

    def _uses_e5_prefixes(self, model_name: str) -> bool:
        lowered = model_name.lower()
        return any(marker in lowered for marker in E5_MODEL_MARKERS)

    def _get_fastembed(self, model_name: Optional[str] = None):
        name = model_name or FASTEMBED_MODEL_NAME
        if name not in self._fastembed_models and not self._fastembed_unavailable:
            try:
                from fastembed import TextEmbedding
                self._fastembed_models[name] = TextEmbedding(model_name=name)
                log.info("Initialized high-performance FastEmbed model: %s", name)
            except Exception as e:
                log.warning("FastEmbed unavailable (%s). Falling back to hash embedder.", e)
                self._fastembed_unavailable = True
        return self._fastembed_models.get(name)

    def _fastembed_dim(self, model_name: Optional[str] = None) -> int:
        name = model_name or FASTEMBED_MODEL_NAME
        model = self._get_fastembed(name)
        if model is None:
            return LOCAL_DIM
        size = getattr(model, "embedding_size", None)
        if size:
            return int(size)
        cached = self._fastembed_dims.get(name)
        if cached:
            return cached
        # Some loaders omit embedding_size. Measure one vector so empty padding
        # stays in the same space as the model output.
        dim = len(self._fastembed_embed("dimension", model_name=name, kind="passage"))
        self._fastembed_dims[name] = dim
        return dim

    def _api_vector_dim(self) -> int:
        if self._api_dim:
            return self._api_dim
        vec = self._embed_api("dimension probe")
        self._api_dim = len(vec)
        return self._api_dim

    def _fastembed_embed(self, text: str, model_name: Optional[str] = None, kind: str = "passage") -> List[float]:
        name = model_name or FASTEMBED_MODEL_NAME
        model = self._get_fastembed(name)
        if model is None:
            return self._local_fallback_embed(text)
        if self._uses_e5_prefixes(name):
            if kind == "query":
                vec = list(model.query_embed([text]))[0]
            else:
                vec = list(model.passage_embed([text]))[0]
        else:
            vec = list(model.embed([text]))[0]
        return self._normalize(np.array(vec, dtype=np.float32)).tolist()

    def resolve_backend(self, prefer_local: bool = False) -> str:
        """
        Picks the backend for a new build: probes API if preferred, otherwise uses FastEmbed.
        """
        if prefer_local:
            return FASTEMBED_BACKEND if not self._fastembed_unavailable else HASH_BACKEND

        if self.api_available():
            try:
                self._embed_api("probe")
                return self.api_backend
            except Exception as e:
                log.info("API embedding unavailable (%s). Using FastEmbed for this build.", e)
                self._api_unavailable = True

        return FASTEMBED_BACKEND if not self._fastembed_unavailable else HASH_BACKEND

    def _embed_api(self, text: str) -> List[float]:
        from app.llm.client import llm_client
        vec = llm_client.embed(text, model=self.model_name)
        normalized = self._normalize(np.array(vec, dtype=np.float32)).tolist()
        self._api_dim = len(normalized)
        return normalized

    def embed_with_backend(self, text: str, backend: str, kind: str = "passage") -> List[float]:
        """
        Embeds with an explicit backend. Raises if the API backend fails, so callers
        never silently mix vector spaces. `kind` is "query" or "passage" for e5 models.
        """
        clean_text = text.strip()
        if backend == FASTEMBED_BACKEND or backend.startswith("fastembed:"):
            model_name = self._model_name_from_backend(backend)
            if not clean_text:
                return [0.0] * self._fastembed_dim(model_name)
            return self._fastembed_embed(clean_text, model_name=model_name, kind=kind)
        if backend == HASH_BACKEND or backend.startswith("local-hash"):
            if not clean_text:
                return [0.0] * LOCAL_DIM
            return self._local_fallback_embed(clean_text)
        if backend.startswith("api:"):
            if not clean_text:
                return [0.0] * self._api_vector_dim()
            return self._embed_api(clean_text)

        # Default to FastEmbed
        if not clean_text:
            return [0.0] * self._fastembed_dim()
        return self._fastembed_embed(clean_text, kind=kind)

    def embed_text(self, text: str) -> List[float]:
        """
        Embeds a single string into a normalized dense vector.
        Uses FastEmbed / API if available and reachable; falls back cleanly to hash.
        """
        clean_text = text.strip()

        # Try API embeddings if key is present and API was not previously marked unavailable
        if self.api_available():
            try:
                if not clean_text:
                    return [0.0] * self._api_vector_dim()
                return self._embed_api(clean_text)
            except Exception as e:
                log.info("API embedding unavailable (%s). Switching to FastEmbed.", e)
                self._api_unavailable = True

        if not clean_text:
            return [0.0] * self._fastembed_dim()
        return self._fastembed_embed(clean_text)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Embeds many strings in one vector space.

        A partial API failure must not leave some vectors in the API space and
        the rest in the FastEmbed space. On any API error the whole batch is
        embedded locally.
        """
        cleaned = [(text or "").strip() for text in texts]
        if self.api_available():
            try:
                slots: List[Optional[List[float]]] = [None] * len(cleaned)
                api_dim = None
                for index, text in enumerate(cleaned):
                    if not text:
                        continue
                    slots[index] = self._embed_api(text)
                    api_dim = len(slots[index])
                if api_dim is None:
                    api_dim = self._api_vector_dim()
                return [slot if slot is not None else [0.0] * api_dim for slot in slots]
            except Exception as e:
                log.info("API embedding unavailable (%s). Switching the whole batch to FastEmbed.", e)
                self._api_unavailable = True

        empty = [0.0] * self._fastembed_dim()
        vectors = [self._fastembed_embed(text) if text else list(empty) for text in cleaned]
        dims = {len(vec) for vec in vectors}
        if len(dims) > 1:
            raise ValueError(f"Mixed local embedding sizes {sorted(dims)}")
        return vectors

    def _local_fallback_embed(self, text: str, dim: int = LOCAL_DIM) -> List[float]:
        """
        Deterministic, fast multilingual representation for offline / sandbox mode.
        Projects character n-grams and word tokens into a fixed-dimension vector space.
        Stopwords are dropped and plurals stemmed, so "what/the/does" cannot make
        unrelated texts look similar.
        """
        words = tokenize(text)
        vec = np.zeros(dim, dtype=np.float32)

        for word in words:
            # Word level hash
            h1 = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
            idx1 = h1 % dim
            sign1 = 1.0 if (h1 >> 8) % 2 == 0 else -1.0
            vec[idx1] += sign1 * 1.5

            # Sub-word char n-grams for multilingual (Sinhala/Tamil/English)
            for n in range(3, min(6, len(word) + 1)):
                ngram = word[:n]
                h2 = int(hashlib.sha256(ngram.encode("utf-8")).hexdigest(), 16)
                idx2 = h2 % dim
                sign2 = 1.0 if (h2 >> 4) % 2 == 0 else -1.0
                vec[idx2] += sign2 * 0.8

        return self._normalize(vec).tolist()


embedding_service = EmbeddingService()
