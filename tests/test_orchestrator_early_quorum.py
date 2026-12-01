# -*- coding: utf-8 -*-
"""خروج مبكر عند اكتمال أغلبية الاتفاق: عاملٌ بطيء لا يؤخّر مهمة حُسمت، ولا يُظلَم في سمعته."""
import asyncio
import time

from ai.mesh_job_orchestrator import MeshJobOrchestrator, STRATEGY_MAJORITY, STRATEGY_REPUTATION

W = [{"peer_id": f"w{i}", "host": "h", "port": i} for i in range(1, 6)]


class FakeNode:
    node_id = "orch"

    def __init__(self):
        self.rep = {}

    def get_reputation(self, pid):
        return {"score": self.rep.get(pid, 0)}

    def update_reputation(self, pid, delta=1, reason=""):
        self.rep[pid] = self.rep.get(pid, 0) + int(delta)


def _orch(delays, digests=None):
    orch = MeshJobOrchestrator(FakeNode())
    digests = digests or {}

    async def fake(worker, kind, payload, timeout):
        wid = worker["peer_id"]
        await asyncio.sleep(delays.get(wid, 0.01))
        d = digests.get(wid, "same")
        return {"ok": True, "worker": wid, "task_id": payload["task_id"], "acked": True,
                "rtt_ms": 1, "error": None, "result": {"ok": True, "output": d}, "digest": d}

    orch._dispatch_one = fake  # type: ignore
    return orch


def _submit(orch, n=3, quorum=2, strategy=STRATEGY_MAJORITY, retry_failed=0):
    return asyncio.run(orch.submit_job("inference_request", {"p": 1}, n_workers=n, strategy=strategy,
                                       quorum=quorum, retry_failed=retry_failed, worker_list=W[:n]))


def test_slow_straggler_does_not_delay_decided_job():
    orch = _orch({"w3": 2.0})
    t = time.monotonic()
    rep = _submit(orch)
    assert time.monotonic() - t < 0.8            # بدونه: ≈2ث
    assert rep["ok"] and rep["quorum_met"] and rep["selection"]["cluster_size"] == 2
    by = {a["worker"]: a for a in rep["all_results"]}
    assert by["w3"]["error"] == "cancelled_early" and by["w3"]["ok"] is False
    assert [a["worker"] for a in rep["all_results"]] == ["w1", "w2", "w3"]   # الترتيب محفوظ


def test_cancelled_worker_not_penalized():
    orch = _orch({"w3": 2.0})
    _submit(orch)
    assert orch.node.rep == {"w1": 2, "w2": 2}   # w3 لا -1 ولا أي تغيير


def test_two_of_five_agreeing_is_not_enough_to_stop():
    # 5 مستهدفين: الأغلبية الصريحة 3؛ اتفاق اثنين فقط لا يحسم رغم quorum=2
    orch = _orch({"w3": 0.4, "w4": 0.4, "w5": 0.4}, digests={"w3": "x", "w4": "x", "w5": "x"})
    t = time.monotonic()
    rep = _submit(orch, n=5)
    assert time.monotonic() - t >= 0.39          # انتظر الباقين
    assert rep["success_count"] == 5 and rep["selection"]["cluster_size"] == 3
    assert rep["winner"]["digest"] == "x"        # الأغلبية الحقيقية فازت لا السابقان


def test_disagreement_never_stops_early():
    orch = _orch({"w3": 0.3}, digests={"w1": "a", "w2": "b", "w3": "a"})
    t = time.monotonic()
    rep = _submit(orch)
    assert time.monotonic() - t >= 0.29
    assert rep["success_count"] == 3 and rep["selection"]["cluster_size"] == 2


def test_env_switch_waits_for_all(monkeypatch):
    monkeypatch.setenv("NSM_ORCH_EARLY_QUORUM", "0")
    orch = _orch({"w3": 0.4})
    assert orch.early_quorum is False
    t = time.monotonic()
    rep = _submit(orch)
    assert time.monotonic() - t >= 0.39 and rep["success_count"] == 3


def test_other_strategies_unaffected():
    orch = _orch({"w3": 0.3})
    t = time.monotonic()
    rep = _submit(orch, strategy=STRATEGY_REPUTATION)
    assert time.monotonic() - t >= 0.29 and rep["success_count"] == 3


def test_early_quorum_with_failure_retry_still_works():
    orch = _orch({"w3": 2.0})
    orch._rank_workers = lambda **kw: W  # type: ignore
    rep = _submit(orch, n=3, retry_failed=1)
    assert rep["ok"] and rep["retries_done"] == 0
