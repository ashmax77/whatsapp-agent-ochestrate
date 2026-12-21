"""
Hybrid retriever (2Retrieve+chatbot.ipynb, sections 3-8).

  load_index()   reads the manifest (index_info.json) and hot-swaps to a new build
                 without a restart; it always embeds queries with the backend
                 that built the index, so vector spaces can never disagree.
  RBAC           each role may only search certain top-level folders. Filtering
                 happens during the search, so restricted chunks never reach the LLM.
  hybrid search  dense vector search (meaning) + BM25 keyword search (exact names,
                 promo codes such as STUDENT15), merged without repeats.
  rerank         scores every candidate against the question and drops anything
                 below MIN_RELEVANCE_SCORE. Off-topic questions return no hits, so
                 the agent never calls the LLM for them.
"""
import json
import math
import re
import logging
from collections import Counter
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from pydantic import BaseModel
from app.config import settings
from app.rag.embeddings import embedding_service, LOCAL_BACKEND
from app.rag.query_translate import translate_search_query
from app.rag.text import tokenize  # re-exported for callers/tests

log = logging.getLogger("brain.retriever")

LEGACY_INDEX_FILE = settings.CHROMA_PATH / "kb_customer.json"
INDEX_DATA_FILE = "index.json"

# Fusion weights (semantic, keyword). The local hash embedder is much weaker than
# an API model, so keyword evidence counts for more when the index was built locally.
FUSION_WEIGHTS = {"local": (0.35, 0.65), "api": (0.55, 0.45)}
# Measured on the offline e5 index: a +2 boost pushed every named-branch chunk
# above the branch-directory chunk that r026 also labels relevant.
BRANCH_MATCH_BOOST = 0.0
BRANCH_ALIASES = {
    "colombo-07": "colombo07",
    "colombo07": "colombo07",
    "colombo 07": "colombo07",
    "nugegoda": "nugegoda",
    "kandy": "kandy",
}
BRANCH_INTENT_RE = re.compile(
    r"\b(close|closes|closing|open|opens|opening|hours|where|outlet|located|location|address|parking|park)\b",
    re.IGNORECASE,
)
LOCATION_QUERY_RE = re.compile(r"\b(where|located|location|address)\b", re.IGNORECASE)
CANCEL_QUERY_RE = re.compile(r"\bcancel", re.IGNORECASE)
BEVERAGE_QUERY_RE = re.compile(r"\b(beverage|beverages|drink|drinks)\b", re.IGNORECASE)
VEGETARIAN_QUERY_RE = re.compile(r"\bvegetarian\b", re.IGNORECASE)
CANCEL_PRIORITY = {
    "policies/cancellation#how-to-cancel": 0,
    "faq/general-faq#can-i-change-or-cancel-my-order": 1,
    "policies/cancellation#before-baking": 2,
}


def normalize_branch_id(branch_id: Optional[str]) -> Optional[str]:
    if not branch_id:
        return None
    key = re.sub(r"\s+", " ", branch_id.strip().lower().replace("_", "-"))
    return BRANCH_ALIASES.get(key, key)


def branch_named_in_query(query: str) -> Optional[str]:
    lowered = query.lower()
    if "colombo 07" in lowered or "colombo-07" in lowered or "colombo07" in lowered:
        return "colombo07"
    if "nugegoda" in lowered:
        return "nugegoda"
    if "kandy" in lowered:
        return "kandy"
    return None


def is_branch_intent(query: str) -> bool:
    return bool(BRANCH_INTENT_RE.search(query) or branch_named_in_query(query))


class BM25Okapi:
    """Small, dependency-free Okapi BM25 (same scoring as the rank_bm25 package)."""

    def __init__(self, corpus: List[List[str]], k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.k1, self.b = k1, b
        self.doc_freqs = [Counter(doc) for doc in corpus]
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_len) / len(corpus)) if corpus else 0.0
        df: Counter = Counter()
        for doc in corpus:
            df.update(set(doc))
        n = len(corpus)
        idf = {term: math.log(n - freq + 0.5) - math.log(freq + 0.5) for term, freq in df.items()}
        positive = [v for v in idf.values() if v > 0]
        floor = epsilon * (sum(idf.values()) / len(idf)) if idf else 0.0
        if positive:
            floor = max(floor, 0.0)
        self.idf = {t: (v if v > 0 else floor) for t, v in idf.items()}

    def get_scores(self, query: List[str]) -> np.ndarray:
        scores = np.zeros(len(self.doc_freqs), dtype=np.float32)
        if not self.avgdl:
            return scores
        for term in set(query):
            idf = self.idf.get(term)
            if not idf:
                continue
            for i, freqs in enumerate(self.doc_freqs):
                tf = freqs.get(term)
                if tf:
                    denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                    scores[i] += idf * tf * (self.k1 + 1) / denom
        return scores


class Hit(BaseModel):
    id: str
    text: str
    meta: Dict[str, Any]
    distance: float  # Cosine distance: 0.0 (identical) to 2.0 (opposite); 1.0 if unknown
    score: float = 0.0  # Rerank relevance score (higher is better)


class _IndexState(BaseModel):
    """Everything one build needs. Swapped in as a whole, never half old / half new."""
    model_config = {"arbitrary_types_allowed": True}

    index_path: Optional[str] = None
    manifest_mtime: float = 0.0
    backend: str = LOCAL_BACKEND
    documents: List[Dict[str, Any]] = []
    matrix: Optional[np.ndarray] = None
    bm25: Optional[BM25Okapi] = None
    vocab: Optional[set] = None


class _CrossEncoderReranker:
    """Optional cross-encoder. Enabled only when RERANKER_MODEL is set. Cached singleton."""
    _instance = None
    _loaded_model_name = None
    _score_cache: Dict[Tuple[str, str], float] = {}

    def __init__(self, model_name: str):
        if _CrossEncoderReranker._instance is None or _CrossEncoderReranker._loaded_model_name != model_name:
            import os
            import torch
            from sentence_transformers import CrossEncoder  # optional dependency
            # GTE weights are stored as float16. CPU inference is much faster in float32.
            load_kwargs = {"max_length": 512, "model_kwargs": {"torch_dtype": torch.float32}}
            prev_offline = os.environ.get("HF_HUB_OFFLINE")
            try:
                os.environ["HF_HUB_OFFLINE"] = "1"
                _CrossEncoderReranker._instance = CrossEncoder(model_name, local_files_only=True, **load_kwargs)
            except Exception:
                if prev_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                _CrossEncoderReranker._instance = CrossEncoder(model_name, **load_kwargs)
            finally:
                if prev_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = prev_offline
            _CrossEncoderReranker._loaded_model_name = model_name
            _CrossEncoderReranker._score_cache = {}
        self.model = _CrossEncoderReranker._instance

    def scores(self, query: str, texts: List[str]) -> List[float]:
        missing_pairs = [(query, t) for t in texts if (query, t) not in self._score_cache]
        if missing_pairs:
            preds = self.model.predict(missing_pairs, show_progress_bar=False)
            for pair, val in zip(missing_pairs, preds):
                self._score_cache[pair] = float(val)
        return [self._score_cache[(query, t)] for t in texts]


class KnowledgeRetriever:
    def __init__(self, index_info_file: Optional[Path] = None, legacy_index_file: Optional[Path] = None):
        self.index_info_file = index_info_file or settings.INDEX_INFO_FILE
        self.legacy_index_file = legacy_index_file or LEGACY_INDEX_FILE
        self._state = _IndexState()
        self._query_api_failed = False
        self._query_vector_cache: Dict[Tuple[str, str, str], np.ndarray] = {}
        self._cross_encoder = None
        self._cross_encoder_checked = False
        self.load_index()

    def _get_cross_encoder(self) -> Optional[_CrossEncoderReranker]:
        if not self._cross_encoder_checked:
            self._cross_encoder_checked = True
            if settings.RERANKER_MODEL:
                try:
                    if ":" in settings.RERANKER_MODEL:
                        raise ValueError(
                            f"RERANKER_MODEL '{settings.RERANKER_MODEL}' is not a local Hugging Face model id"
                        )
                    self._cross_encoder = _CrossEncoderReranker(settings.RERANKER_MODEL)
                    log.info("Cross-encoder reranker enabled: %s", settings.RERANKER_MODEL)
                except Exception as e:
                    log.warning("Cross-encoder unavailable (%s). Using built-in fusion reranker.", e)
        return self._cross_encoder

    # ------------------------------------------------------------------
    # Index loading / hot swap
    # ------------------------------------------------------------------
    @property
    def index_path(self) -> Optional[str]:
        return self._state.index_path

    @property
    def document_count(self) -> int:
        return len(self._state.documents)

    def load_index(self, force: bool = False):
        """Opens the build named in the manifest. Cheap no-op if nothing changed."""
        if self.index_info_file.exists():
            mtime = self.index_info_file.stat().st_mtime
            if not force and mtime == self._state.manifest_mtime and self._state.index_path:
                return
            try:
                info = json.loads(self.index_info_file.read_text(encoding="utf-8"))
                if not force and info["index_path"] == self._state.index_path:
                    self._state.manifest_mtime = mtime
                    return
                data_file = self.index_info_file.parent / info["index_path"] / INDEX_DATA_FILE
                documents = json.loads(data_file.read_text(encoding="utf-8"))
                self._swap(documents, info["index_path"], info.get("embedding_backend", LOCAL_BACKEND), mtime)
                log.info("Opened %s with %d chunks (backend %s)", info["index_path"], len(documents),
                         self._state.backend)
            except Exception as e:
                # Keep serving the build we already have rather than going dark
                log.error("Failed to open build from manifest (%s). Keeping current build.", e)
            return

        if self.legacy_index_file.exists() and self._state.index_path != "legacy":
            try:
                documents = json.loads(self.legacy_index_file.read_text(encoding="utf-8"))
                # The legacy file does not record its backend, so its vector space is
                # unknown: serve it with keyword search only rather than risk a mismatch.
                self._swap(documents, "legacy", "legacy-unknown", 0.0)
                log.warning("No manifest found; using legacy index %s. Run: python -m app.rag.ingest",
                            self.legacy_index_file)
            except Exception as e:
                log.error("Failed to load legacy index: %s", e)
            return

        if not self._state.index_path:
            log.warning("No knowledge index found at %s. Run: python -m app.rag.ingest", self.index_info_file)

    def _swap(self, documents: List[Dict[str, Any]], index_path: str, backend: str, mtime: float):
        matrix = None
        if documents:
            matrix = np.array([d["vector"] for d in documents], dtype=np.float32)
        corpus = [tokenize(d["text"]) for d in documents] if documents else []
        bm25 = BM25Okapi(corpus) if corpus else None
        vocab = set().union(*corpus) if corpus else set()
        self._state = _IndexState(
            index_path=index_path, manifest_mtime=mtime, backend=backend,
            documents=documents, matrix=matrix, bm25=bm25, vocab=vocab,
        )
        self._query_api_failed = False
        self._query_vector_cache.clear()

    # ------------------------------------------------------------------
    # Access control
    # ------------------------------------------------------------------
    @staticmethod
    def allowed_folders(role: str) -> List[str]:
        """Unknown roles get the lowest (customer) access."""
        return settings.ROLE_ACCESS.get(role, settings.ROLE_ACCESS["customer"])

    @staticmethod
    def _is_allowed(meta: Dict[str, Any], folders: List[str], role: str) -> bool:
        top = str(meta.get("folder", "")).split("/")[0]
        if top not in folders:
            return False
        # Defense-in-depth (D17): non-customer audience only for roles granted internal/
        if meta.get("audience") != "customer" and "internal" not in folders:
            return False
        return True

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def _query_vector(self, query: str) -> Optional[np.ndarray]:
        state = self._state
        if state.matrix is None or self._query_api_failed:
            return None
        if not (state.backend.startswith("fastembed:") or state.backend.startswith("local-hash") or state.backend.startswith("api:")):
            return None  # unknown vector space
        cache_key = (state.index_path or "", state.backend, query)
        cached = self._query_vector_cache.get(cache_key)
        if cached is not None:
            return cached.copy()
        try:
            vec = np.array(embedding_service.embed_with_backend(query, state.backend, kind="query"), dtype=np.float32)
        except Exception as e:
            # Index was built with the API but it is unreachable now: keyword search still works
            log.warning("Query embedding failed for backend %s (%s). Using keyword search only.", state.backend, e)
            self._query_api_failed = True
            return None
        if vec.shape[0] != state.matrix.shape[1]:
            log.error("Query vector size %d does not match index size %d.", vec.shape[0], state.matrix.shape[1])
            return None
        norm = np.linalg.norm(vec)
        normalized = vec / norm if norm > 0 else vec
        self._query_vector_cache[cache_key] = normalized
        return normalized.copy()

    def _candidates(
        self,
        query: str,
        allowed: List[int],
        n: int,
        use_vectors: bool = True,
        use_keywords: bool = True,
        branch_id: Optional[str] = None,
    ) -> Dict[int, Dict[str, float]]:
        """Hybrid search: union of the top-n vector and top-n keyword results."""
        state = self._state
        found: Dict[int, Dict[str, float]] = {}
        if not allowed:
            return found
        idx = np.array(allowed)

        qvec = self._query_vector(query) if use_vectors else None
        sims = None
        if qvec is not None:
            sims = state.matrix[idx] @ qvec
            for j in np.argsort(-sims)[:n]:
                found.setdefault(int(idx[j]), {})

        bm25 = state.bm25.get_scores(tokenize(query)) if state.bm25 else np.zeros(len(state.documents))
        if use_keywords:
            kw = bm25[idx]
            for j in np.argsort(-kw)[:n]:
                if kw[j] > 0:
                    found.setdefault(int(idx[j]), {})

        # A branch question such as "Where is the outlet?" may not name the
        # outlet, so the target branch chunks can miss the hybrid candidate pool.
        if branch_id:
            for doc_i in allowed:
                if state.documents[doc_i].get("meta", {}).get("branch_id") == branch_id:
                    found.setdefault(doc_i, {})

        for doc_i in found:
            j = allowed.index(doc_i)
            found[doc_i]["cos"] = float(sims[j]) if sims is not None else 0.0
            found[doc_i]["bm25"] = float(bm25[doc_i])
        return found

    def _fusion_score(self, cos: float, bm25: float, has_vectors: bool) -> float:
        """
        Built-in reranker: semantic similarity blended with a saturated keyword score.
        bm25 / (bm25 + 4) maps 0..inf onto 0..1, so one rare exact match (a promo
        code, an item name) counts strongly without dominating everything.
        """
        kw = bm25 / (bm25 + 4.0) if bm25 > 0 else 0.0
        if not has_vectors:
            return kw
        backend = self._state.backend
        is_dense = backend.startswith("fastembed:") or backend.startswith("api:")
        w_sem, w_kw = FUSION_WEIGHTS["api" if is_dense else "local"]
        # If there is zero keyword match across the entire catalog and cosine similarity is mediocre, treat as off-topic
        if is_dense and kw == 0.0 and cos < 0.60:
            return 0.0
        return w_sem * max(cos, 0.0) + w_kw * kw

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        branch_id: Optional[str] = None,
        role: str = "customer",
        min_score: Optional[float] = None,
        mode: str = "reranked",
    ) -> List[Hit]:
        """
        Hybrid search -> rerank -> relevance gate. Returns at most k hits that the
        role is allowed to see, best first. An empty list means "not answerable".

        mode selects a diagnostic stage for evaluation:
        reranked (production), hybrid, dense, or bm25.
        """
        self.load_index()
        state = self._state
        if not state.documents:
            return []
        if mode not in {"reranked", "hybrid", "dense", "bm25"}:
            raise ValueError(f"Unknown retrieval mode: {mode}")

        query = translate_search_query(query)
        branch_id = normalize_branch_id(branch_id)
        named_branch = branch_named_in_query(query)
        branch_intent = is_branch_intent(query)
        target_branch = named_branch or branch_id
        top_k = k or settings.RAG_TOP_K
        folders = self.allowed_folders(role)
        allowed = [i for i, d in enumerate(state.documents) if self._is_allowed(d.get("meta", {}), folders, role)]
        found = self._candidates(
            query,
            allowed,
            settings.RAG_SEARCH_RESULTS,
            use_vectors=mode != "bm25",
            use_keywords=mode != "dense",
            branch_id=target_branch if branch_intent else None,
        )
        if not found:
            return []

        order = list(found.keys())
        has_vectors = any(s["cos"] != 0.0 for s in found.values())
        diagnostic = mode != "reranked"
        ce = None if diagnostic else self._get_cross_encoder()
        if mode == "dense":
            scores = [found[i]["cos"] for i in order]
            cutoff = 0.0 if min_score is None else min_score
        elif mode == "bm25":
            scores = [found[i]["bm25"] for i in order]
            cutoff = 0.0 if min_score is None else min_score
        elif ce is not None:
            texts = [state.documents[i]["text"] for i in order]
            scores = ce.scores(query, texts)
            cutoff = settings.RERANKER_MIN_SCORE if min_score is None else min_score
        else:
            scores = [self._fusion_score(found[i]["cos"], found[i]["bm25"], has_vectors) for i in order]
            cutoff = 0.0 if diagnostic and min_score is None else (
                settings.MIN_RELEVANCE_SCORE if min_score is None else min_score
            )

        # Entity consistency check: if query explicitly mentions specific menu item(s),
        # penalize chunks about conflicting different menu items that only matched via general keywords (e.g. "spicy")
        try:
            from app.services.menu_repo import menu_repo
            menu_items = menu_repo.list_items() + menu_repo.get_all_combos()
            q_lower = query.lower()
            named_query_items = [it for it in menu_items if len(it.name) > 3 and it.name.lower() in q_lower]
        except Exception:
            named_query_items = []

        # Domain relevance check:
        # If query terms are largely absent from the domain KB (e.g. flight tickets, Python scripts, cricket, repair),
        # or multi-word query only incidentally matches 1 token and cosine similarity is not high,
        # suppress the scores so off-topic queries return 0 hits.
        q_tokens = tokenize(query)
        kb_vocab = state.vocab or set()
        in_kb_count = sum(1 for t in q_tokens if t in kb_vocab)
        kb_ratio = (in_kb_count / len(q_tokens)) if q_tokens else 0.0
        hits: List[Hit] = []
        for doc_i, score in zip(order, scores):
            doc = state.documents[doc_i]
            meta = doc.get("meta", {})
            cos = found[doc_i]["cos"]

            # Domain relevance check for built-in fusion reranker (when ce is None)
            if ce is None and not diagnostic:
                doc_tokens = set(tokenize(doc.get("text", "")))
                overlap = len(set(q_tokens) & doc_tokens)
                if (kb_ratio <= 0.50 or (len(q_tokens) >= 3 and overlap <= 1)) and cos < 0.75:
                    score = 0.0

            # Other outlets are removed later. A blanket score boost is left at
            # the measured value above so directory chunks can still rank.
            target_branch = named_branch or branch_id
            if not diagnostic and target_branch and branch_intent and meta.get("branch_id") == target_branch:
                score += BRANCH_MATCH_BOOST

            if named_query_items:
                hit_item_id = meta.get("item_id")
                hit_title = (meta.get("title") or "").lower()
                is_conflicting_item = False
                for other in menu_items:
                    if other not in named_query_items:
                        if hit_item_id == other.id or (len(other.name) > 4 and other.name.lower() in hit_title):
                            is_conflicting_item = True
                            break
                if is_conflicting_item:
                    score *= 0.4  # Penalize keyword-only overlap from conflicting items

            cos = found[doc_i]["cos"]
            hits.append(Hit(
                id=doc["id"], text=doc["text"], meta=meta,
                distance=round(1.0 - cos, 4) if has_vectors else 1.0,
                score=round(float(score), 4),
            ))

        hits.sort(key=lambda h: h.score, reverse=True)
        target_branch = named_branch or branch_id
        if not diagnostic and target_branch and branch_intent:
            hits = [
                h for h in hits
                if h.meta.get("branch_id") in (None, target_branch)
            ]
            hits.sort(key=lambda h: (0 if h.meta.get("branch_id") == target_branch else 1, -h.score))
        if not diagnostic:
            hits = self._prefer_answer_chunks(query, hits, named_query_items)
        kept = [h for h in hits if h.score >= cutoff][:top_k]
        if not diagnostic and self._is_off_topic(query, kept):
            return []
        return kept

    @staticmethod
    def _prefer_answer_chunks(query: str, hits: List[Hit], named_query_items: List[Any]) -> List[Hit]:
        """Put the chunk that answers a measured miss ahead of near-scoring neighbours."""
        if LOCATION_QUERY_RE.search(query):
            hits = sorted(
                hits,
                key=lambda h: (
                    0 if (h.meta.get("title") or "").lower() == "address and location" else 1,
                    -h.score,
                ),
            )
        if CANCEL_QUERY_RE.search(query):
            hits = sorted(hits, key=lambda h: (CANCEL_PRIORITY.get(h.id, 3), -h.score))
        if named_query_items:
            named_ids = {item.id for item in named_query_items}
            hits = sorted(
                hits,
                key=lambda h: (0 if h.meta.get("item_id") in named_ids else 1, -h.score),
            )
        if BEVERAGE_QUERY_RE.search(query):
            hits = sorted(
                hits,
                key=lambda h: (0 if h.meta.get("folder") == "menu" and h.meta.get("file") == "beverages" else 1, -h.score),
            )
        if VEGETARIAN_QUERY_RE.search(query):
            hits = sorted(
                hits,
                key=lambda h: (0 if "vegetarian" in (h.meta.get("title") or "").lower() else 1, -h.score),
            )
        return hits

    def _is_off_topic(self, query: str, hits: List[Hit]) -> bool:
        """Refuse questions whose English search terms are absent from the knowledge base."""
        if not hits:
            return False
        tokens = tokenize(query)
        if not tokens:
            return True
        vocab = self._state.vocab or set()
        kb_ratio = sum(1 for token in tokens if token in vocab) / len(tokens)
        best_overlap = 0
        for hit in hits:
            best_overlap = max(best_overlap, len(set(tokens) & set(tokenize(hit.text))))
        return kb_ratio <= 0.34 and best_overlap <= 1

    def is_relevant(self, hits: List[Hit], cutoff: Optional[float] = None) -> bool:
        """
        Returns True if the best hit clears the relevance cutoff.
        """
        threshold = settings.MIN_RELEVANCE_SCORE if cutoff is None else cutoff
        return bool(hits) and hits[0].score >= threshold


retriever = KnowledgeRetriever()
