# -*- coding: utf-8 -*-
"""البحث الجماعي: شريحة العامل الفاشل تُعاد على بديل بدل ضياع وثائقها بصمت."""
import asyncio

import pytest

from ai import mesh_task_protocol as mt
from ai.mesh_job_orchestrator import MeshJobOrchestrator

PEERS = [{"id": f"w{i}", "host": f"h{i}", "port": i, "capabilities": ["text"]} for i in (1, 2, 3, 4)]
CORPUS = [
    {"source_id": "edu", "text": "الذكاء الاصطناعي في التعليم يحسّن التخصيص."},
    {"source_id": "edu2", "text": "التعليم الذكي والذكاء الاصطناعي يرفعان الجودة."},
    {"source_id": "food", "text": "وصفات الطبخ التقليدية متنوعة."},
    {"source_id": "food2", "text": "الطبخ والوصفات في المطبخ العربي."},
]


class FakeNode:
    node_id = "orch"

    def __init__(self, dead=(), garbage=()):
        self.dead = set(dead)
        self.garbage = set(garbage)
        self.calls = []

    def _get_active_peers_list(self, require_capabilities=None):
        return list(PEERS)

    def get_reputation(self, p=None):
        return {"score": 0}

    def update_reputation(self, *a, **k):
        return {"score": 0}

    def _load_state(self):
        return {"nodes": {}, "job_decisions": {}}

    def _save_state(self, s):
        pass

    async def request_from_peer(self, host, port, kind, data, timeout=12.0):
        self.calls.append((host, data.get("task_id"), data.get("retry_of")))
        if host in self.dead:
            raise ConnectionError("down")
        if host in self.garbage:  # خطأ غير قابل للإعادة (عيب في المهمة)
            return {"ok": True, "acked": True, "result": {"ok": False, "error": "duplicate_rejected"}}
        return {"ok": True, "acked": True, "result": mt.dispatch_task(kind, data), "mode": "rpc"}


def _search(node, **kw):
    orch = MeshJobOrchestrator(node)
    workers = [{"peer_id": p["id"], "host": p["host"], "port": p["port"]} for p in PEERS[:2]]
    return asyncio.run(orch.submit_collective_search(
        "التعليم الذكاء", CORPUS, top_k=4, n_workers=2, worker_list=workers, quorum=1, **kw))


def _ids(rep):
    return {h["source_id"] for h in rep["hits"]}


def test_baseline_all_alive_no_retry():
    rep = _search(FakeNode())
    assert rep["ok"] and rep["retries_done"] == 0 and rep["retry_budget"] == 1
    assert {"edu", "edu2"} <= _ids(rep)


def test_dead_worker_shard_is_recovered_on_alternate():
    node = FakeNode(dead={"h1"})
    rep = _search(node)
    assert rep["retries_done"] == 1
    assert {"edu", "edu2"} <= _ids(rep)       # وثائق الشريحة المفقودة عادت عبر بديل
    retried = [c for c in node.calls if c[2]]
    assert len(retried) == 1 and retried[0][0] in ("h3", "h4")   # بديل لم يُستخدم


def test_retry_zero_keeps_old_behaviour_shard_lost():
    node = FakeNode(dead={"h1"})
    rep = _search(node, retry_failed=0)
    assert rep["retries_done"] == 0 and rep["retry_budget"] == 0
    assert not any(c[2] for c in node.calls)
    assert "edu" not in _ids(rep) or "edu2" not in _ids(rep)


def test_non_retryable_error_is_not_retried():
    node = FakeNode(garbage={"h1"})
    rep = _search(node)
    assert rep["retries_done"] == 0


def test_failed_alternate_triggers_next_alternate_within_budget():
    node = FakeNode(dead={"h1", "h3"})
    rep = _search(node, retry_failed=2)
    assert rep["retries_done"] == 2
    assert {"edu", "edu2"} <= _ids(rep)


def test_budget_caps_retries_and_no_alternates_is_safe():
    node = FakeNode(dead={"h1", "h2", "h3", "h4"})
    rep = _search(node, retry_failed=5)
    assert rep["retries_done"] == 2           # البدلاء المتاحون فقط (h3,h4)
    assert rep["ok"] is False and rep["error"] == "no_hits"


def test_auto_and_garbage_budget_do_not_crash():
    assert _search(FakeNode(dead={"h1"}), retry_failed="auto")["retries_done"] >= 1
    assert _search(FakeNode(dead={"h1"}), retry_failed="abc")["retry_budget"] == 1


def test_summary_and_web_task_forward_retry_failed(monkeypatch):
    orch = MeshJobOrchestrator(FakeNode())
    seen = []

    async def fake_submit_job(kind, payload=None, **kw):
        seen.append(kw.get("retry_failed"))
        return {"ok": True, "winner": {"result": {}}}

    monkeypatch.setattr(orch, "submit_job", fake_submit_job)
    asyncio.run(orch.submit_web_task("https://example.com", retry_failed=0))
    asyncio.run(orch.submit_web_task("https://example.com"))
    asyncio.run(orch.submit_collective_summary(
        "q", [{"source_id": "a", "text": "نص"}], retry_failed="auto",
        worker_list=[{"peer_id": "w1", "host": "h1", "port": 1}]))
    assert seen == [0, 1, "auto"]
