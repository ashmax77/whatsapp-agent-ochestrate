import json
import logging
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from app.rag.ingest import ingest_kb, prune_builds
from app.rag.kb_loader import KBLoader

FRONT = "---\naudience: customer\nlast_updated: 2026-11-09\n---\n"


class TestBlueGreenIngest(unittest.TestCase):
    def setUp(self):
        self.chroma = Path(tempfile.mkdtemp(prefix="chroma_test_"))
        logging.disable(logging.CRITICAL)

    def tearDown(self):
        logging.disable(logging.NOTSET)
        shutil.rmtree(self.chroma, ignore_errors=True)

    def _build(self, **kwargs):
        return ingest_kb(chroma_path=self.chroma, prefer_local=True, **kwargs)

    def test_build_writes_manifest_and_verified_index(self):
        self.assertEqual(self._build(), 0)
        info = json.loads((self.chroma / "index_info.json").read_text(encoding="utf-8"))
        build = self.chroma / info["index_path"]
        self.assertTrue(info["index_path"].startswith("build_"))
        self.assertTrue((build / "index.json").exists())
        self.assertTrue((build / "menu_summary.csv").exists())
        docs = json.loads((build / "index.json").read_text(encoding="utf-8"))
        self.assertEqual(info["chunk_count"], len(docs))
        self.assertEqual(info["embedding_dim"], len(docs[0]["vector"]))
        self.assertFalse(any(d["meta"]["audience"] != "customer" for d in docs))
        self.assertFalse((self.chroma / "index_info.tmp").exists())

    def test_old_builds_are_pruned_keeping_two(self):
        for _ in range(3):
            self.assertEqual(self._build(), 0)
        builds = sorted(p.name for p in self.chroma.glob("build_*"))
        self.assertEqual(len(builds), 2)
        live = json.loads((self.chroma / "index_info.json").read_text(encoding="utf-8"))["index_path"]
        self.assertIn(live, builds)

    def test_prune_never_removes_live_build(self):
        for name in ("build_1", "build_2", "build_3"):
            (self.chroma / name).mkdir()
        removed = prune_builds(self.chroma, keep=1, live_build="build_1")
        self.assertEqual(removed, ["build_2"])
        self.assertTrue((self.chroma / "build_1").exists())

    def test_failed_preflight_keeps_previous_build_live(self):
        self.assertEqual(self._build(), 0)
        before = (self.chroma / "index_info.json").read_text(encoding="utf-8")

        empty_kb = Path(tempfile.mkdtemp(prefix="empty_kb_"))
        try:
            loader = KBLoader(kb_path=empty_kb, branches_path=empty_kb / "none.json")
            loader.menu_summary_rows = lambda: []  # no summaries either -> zero chunks
            loader.build_summary_chunks = lambda: []
            self.assertEqual(self._build(loader=loader), 1)
        finally:
            shutil.rmtree(empty_kb, ignore_errors=True)

        self.assertEqual((self.chroma / "index_info.json").read_text(encoding="utf-8"), before)
        self.assertEqual(len(list(self.chroma.glob("build_*"))), 1)

    def test_embedding_failure_midway_keeps_previous_build_live(self):
        self.assertEqual(self._build(), 0)
        before = (self.chroma / "index_info.json").read_text(encoding="utf-8")
        calls = {"n": 0}

        def flaky(text, backend):
            calls["n"] += 1
            if calls["n"] > 5:
                raise RuntimeError("network dropped")
            return [0.1] * 384

        with mock.patch("app.rag.ingest.embedding_service.embed_with_backend", side_effect=flaky):
            self.assertEqual(self._build(), 1)

        self.assertEqual((self.chroma / "index_info.json").read_text(encoding="utf-8"), before)
        self.assertEqual(len(list(self.chroma.glob("build_*"))), 1)

    def test_reuse_skips_embedding_when_the_live_index_matches(self):
        self.assertEqual(self._build(), 0)
        before = json.loads((self.chroma / "index_info.json").read_text(encoding="utf-8"))

        with mock.patch("app.rag.ingest.embedding_service.embed_with_backend") as embed, mock.patch(
            "app.rag.ingest.embedding_service.resolve_backend"
        ) as resolve:
            self.assertEqual(self._build(reuse_if_current=True), 0)

        embed.assert_not_called()
        resolve.assert_not_called()
        after = json.loads((self.chroma / "index_info.json").read_text(encoding="utf-8"))
        self.assertEqual(after["index_path"], before["index_path"])
        self.assertEqual(after["kb_hash"], before["kb_hash"])

    def test_reuse_rebuilds_when_the_stored_fingerprint_is_stale(self):
        self.assertEqual(self._build(), 0)
        manifest_path = self.chroma / "index_info.json"
        stale = json.loads(manifest_path.read_text(encoding="utf-8"))
        stale["kb_hash"] = "stale-fingerprint"
        manifest_path.write_text(json.dumps(stale), encoding="utf-8")

        self.assertEqual(self._build(reuse_if_current=True), 0)
        rebuilt = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertNotEqual(rebuilt["index_path"], stale["index_path"])
        self.assertNotEqual(rebuilt["kb_hash"], "stale-fingerprint")

    def test_reuse_rebuilds_when_the_live_backend_does_not_match(self):
        self.assertEqual(self._build(), 0)
        manifest_path = self.chroma / "index_info.json"
        mismatched = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatched["embedding_backend"] = "api:gemini-embedding-2"
        manifest_path.write_text(json.dumps(mismatched), encoding="utf-8")

        self.assertEqual(self._build(reuse_if_current=True), 0)
        rebuilt = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertNotEqual(rebuilt["index_path"], mismatched["index_path"])
        self.assertTrue(str(rebuilt["embedding_backend"]).startswith(("fastembed:", "local-hash")))


if __name__ == "__main__":
    unittest.main()

