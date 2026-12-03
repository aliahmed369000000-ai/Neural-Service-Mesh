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


# ── عامل بيزنطي في map_reduce_map: الـdigest كان {"ok": True} فقط فتتساوى النتيجة الخاطئة مع الصحيحة ──
import pytest  # noqa: E402

from ai import mesh_task_protocol as mt  # noqa: E402
from ai.mesh_job_orchestrator import _result_digest  # noqa: E402

_OPS = {
    "wordcount": {"lines": ["a b a", "c d c c"]},
    "sum": {"lines": ["1 2 3", "4.5"]},
    "filter": {"lines": ["x y", "y z", "q"], "filter_contains": "y"},
}


def _map(wid, op="wordcount", wrong=False):
    r = mt.execute_map({"chunk_id": "c", "op": op, "task_id": f"t_{wid}", **_OPS[op]})
    r["worker_node"] = wid
    if wrong:
        r["partial"] = {"counts": {"zzz": 999}, "lines": 9, "sum": -1.0, "count": 0, "kept": ["bad"],
                        "kept_count": 99, "in_count": 9}
    return r


@pytest.mark.parametrize("op", list(_OPS))
def test_map_digest_separates_wrong_result_but_ignores_worker_identity(op):
    a, b = _map("w1", op), _map("w2", op)
    assert a["task_id"] != b["task_id"]                       # معرّفات فريدة لا تدخل في الاتفاق
    assert _result_digest(a) == _result_digest(b)             # عاملان سليمان يتفقان
    assert _result_digest(a) != _result_digest(_map("w3", op, wrong=True))


class _RpcNode(FakeNode):
    """يمرّ الطلب عبر _dispatch_one الحقيقي (فيُحسب الـdigest الحقيقي)؛ w1 بيزنطي وأسرع الجميع."""

    def __init__(self, delays):
        super().__init__()
        self.delays = delays

    async def request_from_peer(self, host, port, kind, data, timeout=15.0, **kw):
        wid = f"w{port}"
        await asyncio.sleep(self.delays[wid])
        return {"ok": True, "result": _map(wid, wrong=(wid == "w1")), "acked": True}


def _byz_job(orch):
    return asyncio.run(orch.submit_job(mt.KIND_MAP, {"chunk_id": "c", "op": "wordcount", **_OPS["wordcount"]},
                                       n_workers=3, strategy=STRATEGY_MAJORITY, quorum=2, retry_failed=0,
                                       worker_list=W[:3]))


def test_byzantine_map_worker_cannot_win_majority():
    orch = MeshJobOrchestrator(_RpcNode({"w1": 0.01, "w2": 0.04, "w3": 0.07}))
    rep = _byz_job(orch)
    assert rep["ok"] and rep["quorum_met"]
    assert rep["winner"]["worker"] in ("w2", "w3")
    assert rep["winner"]["result"]["partial"] == _map("x")["partial"]      # النتيجة الصحيحة هي التي فازت
    assert rep["selection"]["cluster_size"] == 2


def test_byzantine_map_worker_cannot_capture_via_reputation():
    orch = MeshJobOrchestrator(_RpcNode({"w1": 0.01, "w2": 0.04, "w3": 0.07}))
    winners = [_byz_job(orch)["winner"]["worker"] for _ in range(6)]
    assert "w1" not in winners
    assert orch.node.rep.get("w1", 0) == 0 and orch.node.rep["w2"] > 0     # السمعة تذهب للمتفقين الصادقين
