# -*- coding: utf-8 -*-
"""البحث الجماعي يغذّي سمعة العمال: نجاح +1، فشل قابل للإعادة -1، وعيب المهمة محايد."""
import asyncio

from ai import mesh_task_protocol as mt
from ai.mesh_job_orchestrator import MeshJobOrchestrator

PEERS = [{"id": f"w{i}", "host": f"h{i}", "port": i, "capabilities": ["text"]} for i in (1, 2, 3)]
CORPUS = [
    {"source_id": "a", "text": "الذكاء الاصطناعي في التعليم يحسّن التخصيص."},
    {"source_id": "b", "text": "التعليم الذكي يرفع الجودة."},
]


class FakeNode:
    node_id = "orch"

    def __init__(self, dead=(), bad_task=(), rep_raises=False):
        self.dead, self.bad_task, self.rep_raises = set(dead), set(bad_task), rep_raises
        self.rep = []

    def _get_active_peers_list(self, require_capabilities=None):
        return list(PEERS)

    def get_reputation(self, p=None):
        return {"score": 0}

    def update_reputation(self, pid, delta=1, reason=""):
        if self.rep_raises:
            raise RuntimeError("state locked")
        self.rep.append((pid, delta, reason))

    def _load_state(self):
        return {"nodes": {}, "job_decisions": {}}

    def _save_state(self, s):
        pass

    async def request_from_peer(self, host, port, kind, data, timeout=12.0):
        if host in self.dead:
            raise ConnectionError("down")
        if host in self.bad_task:
            return {"ok": True, "acked": True, "result": {"ok": False, "error": "duplicate_rejected"}}
        return {"ok": True, "acked": True, "result": mt.dispatch_task(kind, data), "mode": "rpc"}


def _search(node, **kw):
    workers = [{"peer_id": p["id"], "host": p["host"], "port": p["port"]} for p in PEERS[:2]]
    return asyncio.run(MeshJobOrchestrator(node).submit_collective_search(
        "التعليم", CORPUS, top_k=2, n_workers=2, worker_list=workers, quorum=1, **kw))


def _by_worker(node):
    out = {}
    for pid, delta, reason in node.rep:
        out.setdefault(pid, []).append((delta, reason.split(":")[0]))
    return out


def test_success_rewards_workers():
    node = FakeNode()
    _search(node)
    got = _by_worker(node)
    assert got["w1"] == [(1, "search_ok")] and got["w2"] == [(1, "search_ok")]


def test_dead_worker_penalised_and_alternate_rewarded():
    node = FakeNode(dead={"h1"})
    _search(node)
    got = _by_worker(node)
    assert got["w1"] == [(-1, "search_fail")]
    assert got["w3"] == [(1, "search_ok")]      # البديل الذي أنقذ الشريحة
    assert got["w2"] == [(1, "search_ok")]


def test_retry_zero_still_penalises_failure():
    node = FakeNode(dead={"h1"})
    _search(node, retry_failed=0)
    assert _by_worker(node)["w1"] == [(-1, "search_fail")]
    assert "w3" not in _by_worker(node)


def test_task_defect_is_neutral():
    node = FakeNode(bad_task={"h1"})
    _search(node)
    assert "w1" not in _by_worker(node)


def test_reputation_failure_does_not_break_search():
    rep = _search(FakeNode(rep_raises=True))
    assert rep["ok"] is True


def test_local_fallback_does_not_touch_reputation():
    class Empty(FakeNode):  # لا عمال نشطون ⇒ المسار المحلي
        def _get_active_peers_list(self, require_capabilities=None):
            return []
    n2 = Empty()
    rep = asyncio.run(MeshJobOrchestrator(n2).submit_collective_search(
        "التعليم", CORPUS, top_k=2, n_workers=1, quorum=1))
    assert rep["ok"] is True and n2.rep == []
