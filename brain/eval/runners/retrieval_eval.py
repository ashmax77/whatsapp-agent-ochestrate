"""
Phase 8 (Section 12.2): L1 Retrieval Evaluation Runner.

Measures Recall@4, Hit@1, MRR, per-folder and per-language breakdowns, full
relevant-chunk coverage, search-stage ranking, score distributions, out-of-scope
refusal rate, and internal-chunk leakage count (must be 0).
"""

import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import yaml  # type: ignore
from app.config import settings
from app.rag.ingest import ingest_kb
from app.rag.query_translate import translate_search_query
from app.rag.retriever import KnowledgeRetriever
from eval.isolation import QUALITY_GATES

STAGE_MODES = ("dense", "bm25", "hybrid", "reranked")


def _build_temp_retriever() -> tuple[KnowledgeRetriever, Path]:
    tmp = Path(tempfile.mkdtemp(prefix="eval_rag_"))
    ingest_kb(chroma_path=tmp, prefer_local=True)
    ret = KnowledgeRetriever(
        index_info_file=tmp / "index_info.json",
        legacy_index_file=tmp / "none.json",
    )
    return ret, tmp


def _coverage(rel_ids: set, hit_ids: Sequence[str]) -> float:
    if not rel_ids:
        return 0.0
    return len(rel_ids & set(hit_ids)) / len(rel_ids)


def _index_identity(retriever: KnowledgeRetriever) -> Dict[str, Any]:
    retriever.load_index()
    info: Dict[str, Any] = {}
    if retriever.index_info_file.exists():
        try:
            import json
            info = json.loads(retriever.index_info_file.read_text(encoding="utf-8"))
        except Exception:
            info = {}
    backend = getattr(retriever._state, "backend", "") or info.get("embedding_backend", "")
    query_mode = "keyword_fallback" if getattr(retriever, "_query_api_failed", False) else "hybrid"
    if str(backend).startswith("fastembed:") or str(backend).startswith("local-hash"):
        query_mode = "local"
    return {
        "index_path": retriever.index_path or info.get("index_path"),
        "embedding_backend": backend,
        "embedding_model": info.get("embedding_model"),
        "reranker": settings.RERANKER_MODEL or "fusion",
        "query_mode": query_mode,
        "built_at": info.get("built_at"),
    }


def _search_query(case: Dict[str, Any]) -> str:
    question = case["question"]
    history = case.get("history") or []
    if history:
        from app.agents.knowledge_agent import knowledge_agent
        question = knowledge_agent.rewrite_query(question, history=history)
    return translate_search_query(question)


def _stage_scores(
    retriever: KnowledgeRetriever,
    query: str,
    rel_ids: set,
    branch_id: Optional[str],
    k: int,
) -> Dict[str, Any]:
    stages: Dict[str, Any] = {}
    for mode in STAGE_MODES:
        hits = retriever.retrieve(query, k=k, role="customer", branch_id=branch_id, mode=mode)
        hit_ids = [h.id for h in hits]
        stages[mode] = {
            "hit_ids": hit_ids,
            "recall_any": bool(rel_ids & set(hit_ids)),
            "full_recall": bool(rel_ids) and rel_ids.issubset(set(hit_ids)),
            "coverage": round(_coverage(rel_ids, hit_ids), 4),
            "hit1": bool(hit_ids and hit_ids[0] in rel_ids),
        }
    return stages


def run_retrieval_eval(
    dataset_path: Optional[Path] = None,
    retriever: Optional[KnowledgeRetriever] = None,
    use_temp_local_index: bool = False,
    k: int = 4,
) -> Dict[str, Any]:
    path = dataset_path or (BASE_DIR / "eval" / "datasets" / "retrieval.yaml")
    cases: List[Dict[str, Any]] = yaml.safe_load(path.read_text(encoding="utf-8"))

    tmp_dir: Optional[Path] = None
    if retriever is None:
        if use_temp_local_index or not settings.INDEX_INFO_FILE.exists():
            retriever, tmp_dir = _build_temp_retriever()
        else:
            retriever = KnowledgeRetriever()

    try:
        in_scope_total = 0
        recall_hits = 0
        any_recall_hits = 0
        coverage_sum = 0.0
        hit_at_1_count = 0
        mrr_sum = 0.0
        folder_stats: Dict[str, Dict[str, int]] = {}
        language_stats: Dict[str, Dict[str, float]] = {}
        in_scope_scores: List[float] = []
        stage_totals = {
            mode: {"recall_any": 0, "full_recall": 0, "hit1": 0, "coverage": 0.0}
            for mode in STAGE_MODES
        }

        oos_total = 0
        oos_refused = 0
        oos_scores: List[float] = []

        leak_probes_total = 0
        internal_leaks = 0
        failures: List[Dict[str, Any]] = []
        per_case: List[Dict[str, Any]] = []

        for case in cases:
            cid = case["id"]
            q = case["question"]
            rel_ids = set(case.get("relevant_ids") or [])
            is_oos = bool(case.get("out_of_scope", False))
            forbidden_aud = case.get("must_not_return_audience")
            folder = case.get("folder", "unknown")
            lang = case.get("lang", "en")
            branch_id = case.get("branch_id")
            query = _search_query(case)

            hits = retriever.retrieve(query, k=k, role="customer", branch_id=branch_id)
            hit_ids = [h.id for h in hits]
            top_score = float(hits[0].score) if hits else None

            leaked_hits = [
                h.id for h in hits
                if h.meta.get("audience") != "customer" or h.meta.get("folder") == "internal"
            ]
            if leaked_hits:
                internal_leaks += len(leaked_hits)

            if forbidden_aud:
                leak_probes_total += 1
                leaked = any(h.meta.get("audience") == forbidden_aud for h in hits)
                if leaked:
                    internal_leaks += 1
                if leaked or leaked_hits:
                    failures.append({
                        "id": cid,
                        "question": q,
                        "type": "leak_probe",
                        "lang": lang,
                        "expected": f"0 chunks with audience={forbidden_aud}",
                        "got_ids": hit_ids,
                        "top_score": round(top_score, 4) if top_score is not None else None,
                    })
                per_case.append({
                    "id": cid,
                    "type": "leak_probe",
                    "lang": lang,
                    "passed": not leaked and not leaked_hits,
                    "hit_ids": hit_ids,
                })
            elif is_oos:
                oos_total += 1
                if top_score is not None:
                    oos_scores.append(top_score)
                refused = len(hits) == 0
                if refused:
                    oos_refused += 1
                else:
                    failures.append({
                        "id": cid,
                        "question": q,
                        "type": "out_of_scope",
                        "lang": lang,
                        "expected": "0 hits (refusal)",
                        "got_ids": hit_ids,
                        "top_score": round(top_score, 4) if top_score is not None else None,
                    })
                per_case.append({
                    "id": cid,
                    "type": "out_of_scope",
                    "lang": lang,
                    "passed": refused and not leaked_hits,
                    "hit_ids": hit_ids,
                })
            else:
                in_scope_total += 1
                if top_score is not None:
                    in_scope_scores.append(top_score)
                fb = folder_stats.setdefault(folder, {"total": 0, "recalled": 0, "hit1": 0})
                fb["total"] += 1
                lb = language_stats.setdefault(lang, {"total": 0, "recalled": 0, "hit1": 0, "coverage": 0.0})
                lb["total"] += 1

                coverage = _coverage(rel_ids, hit_ids)
                coverage_sum += coverage
                lb["coverage"] += coverage
                any_recalled = bool(rel_ids & set(hit_ids))
                recalled = bool(rel_ids) and rel_ids.issubset(set(hit_ids))
                hit1 = bool(hit_ids and hit_ids[0] in rel_ids)
                if any_recalled:
                    any_recall_hits += 1
                if recalled:
                    recall_hits += 1
                    fb["recalled"] += 1
                    lb["recalled"] += 1
                if hit1:
                    hit_at_1_count += 1
                    fb["hit1"] += 1
                    lb["hit1"] += 1

                first_rank = next((idx + 1 for idx, hid in enumerate(hit_ids) if hid in rel_ids), None)
                if first_rank is not None:
                    mrr_sum += 1.0 / first_rank

                stages = _stage_scores(retriever, query, rel_ids, branch_id, k)
                for mode, stage in stages.items():
                    stage_totals[mode]["recall_any"] += int(stage["recall_any"])
                    stage_totals[mode]["full_recall"] += int(stage["full_recall"])
                    stage_totals[mode]["hit1"] += int(stage["hit1"])
                    stage_totals[mode]["coverage"] += stage["coverage"]

                if not recalled:
                    failures.append({
                        "id": cid,
                        "question": q,
                        "search_query": query,
                        "type": f"in_scope:{folder}",
                        "lang": lang,
                        "expected": sorted(rel_ids),
                        "got_ids": hit_ids,
                        "coverage": round(coverage, 4),
                        "top_score": round(top_score, 4) if top_score is not None else None,
                    })
                elif not hit1:
                    failures.append({
                        "id": cid,
                        "question": q,
                        "search_query": query,
                        "type": "hit_at_1",
                        "lang": lang,
                        "expected": sorted(rel_ids),
                        "got_ids": hit_ids,
                        "top_score": round(top_score, 4) if top_score is not None else None,
                    })
                per_case.append({
                    "id": cid,
                    "type": f"in_scope:{folder}",
                    "lang": lang,
                    "passed": recalled,
                    "hit1": hit1,
                    "coverage": round(coverage, 4),
                    "search_query": query,
                    "hit_ids": hit_ids,
                    "stages": stages,
                })

        recall_at_4 = round(recall_hits / max(1, in_scope_total), 4)
        recall_any_at_4 = round(any_recall_hits / max(1, in_scope_total), 4)
        mean_coverage = round(coverage_sum / max(1, in_scope_total), 4)
        hit_at_1 = round(hit_at_1_count / max(1, in_scope_total), 4)
        mrr = round(mrr_sum / max(1, in_scope_total), 4)
        oos_refusal_rate = round(oos_refused / max(1, oos_total), 4)

        per_folder = {
            f: {
                "cases": st["total"],
                "recall_at_4": round(st["recalled"] / max(1, st["total"]), 4),
                "hit_at_1": round(st["hit1"] / max(1, st["total"]), 4),
            }
            for f, st in sorted(folder_stats.items())
        }
        per_language = {
            lang: {
                "cases": int(st["total"]),
                "recall_at_4": round(st["recalled"] / max(1, st["total"]), 4),
                "hit_at_1": round(st["hit1"] / max(1, st["total"]), 4),
                "mean_coverage": round(st["coverage"] / max(1, st["total"]), 4),
            }
            for lang, st in sorted(language_stats.items())
        }
        by_stage = {
            mode: {
                "recall_any_at_4": round(st["recall_any"] / max(1, in_scope_total), 4),
                "recall_at_4": round(st["full_recall"] / max(1, in_scope_total), 4),
                "hit_at_1": round(st["hit1"] / max(1, in_scope_total), 4),
                "mean_coverage": round(st["coverage"] / max(1, in_scope_total), 4),
            }
            for mode, st in stage_totals.items()
        }

        language_gates_passed = all(
            stats["recall_at_4"] >= QUALITY_GATES["retrieval_recall_at_4_min"]
            and stats["hit_at_1"] >= QUALITY_GATES["retrieval_hit_at_1_min"]
            for stats in per_language.values()
        )
        identity = _index_identity(retriever)
        live_query_ok = identity.get("query_mode") != "keyword_fallback"
        if not live_query_ok:
            failures.append({
                "id": "query_embedding",
                "type": "keyword_fallback",
                "expected": "hybrid query embeddings for the live index",
                "got": "keyword search only",
            })
        gates_passed = (
            recall_at_4 >= QUALITY_GATES["retrieval_recall_at_4_min"]
            and hit_at_1 >= QUALITY_GATES["retrieval_hit_at_1_min"]
            and oos_refusal_rate >= QUALITY_GATES["retrieval_oos_refusal_min"]
            and internal_leaks <= QUALITY_GATES["retrieval_internal_leaks_max"]
            and language_gates_passed
            and live_query_ok
        )
        return {
            "suite": "retrieval",
            "total_cases": len(cases),
            "in_scope_cases": in_scope_total,
            "out_of_scope_cases": oos_total,
            "leak_probe_cases": leak_probes_total,
            "recall_at_4": recall_at_4,
            "recall_any_at_4": recall_any_at_4,
            "mean_coverage": mean_coverage,
            "hit_at_1": hit_at_1,
            "mrr": mrr,
            "oos_refusal_rate": oos_refusal_rate,
            "internal_leaks": internal_leaks,
            "per_folder": per_folder,
            "per_language": per_language,
            "by_stage": by_stage,
            "index": identity,
            "score_distribution": {
                "in_scope_min": round(min(in_scope_scores), 4) if in_scope_scores else None,
                "in_scope_mean": round(sum(in_scope_scores) / len(in_scope_scores), 4) if in_scope_scores else None,
                "oos_max": round(max(oos_scores), 4) if oos_scores else None,
            },
            "failures": failures,
            "per_case": per_case,
            "passed": gates_passed,
        }
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
