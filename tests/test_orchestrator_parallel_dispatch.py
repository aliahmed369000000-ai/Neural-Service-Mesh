# -*- coding: utf-8 -*-
"""توزيع عمال المهمة الواحدة بالتوازي: المهل لا تتراكم، الترتيب محفوظ، وفشل عامل لا يُسقط البقية."""
import asyncio
import time

from ai.mesh_job_orchestrator import MeshJobOrchestrator, STRATEGY_MAJORITY

WORKERS = [{"peer_id": f"w{i}", "host": "h", "port": i} for i in (1, 2, 3)]


class FakeNode:
    node_id = "orch"

    def __init__(self):
        self.rep = {}

    def get_reputation(self, pid):
        return {"score": self.rep.get(pid, 0)}

    def update_reputation(self, pid, delta=1, reason=""):
        self.rep[pid] = self.rep.get(pid, 0) + int(delta)


def _orch(delay=0.2, fail=()):
    orch = MeshJobOrchestrator(FakeNode())
    started = []

    async def fake(worker, kind, payload, timeout):
        wid = worker["peer_id"]
        started.append(wid)
        await asyncio.sleep(delay)
        if wid in fail:
            raise RuntimeError("boom")
        return {"ok": True, "worker": wid, "task_id": payload["task_id"], "acked": True, "rtt_ms": 1,
                "error": None, "result": {"ok": True, "output": "same"}, "digest": "d"}

    orch._dispatch_one = fake  # type: ignore
    return orch, started


def _submit(orch):
    return asyncio.run(orch.submit_job("inference_request", {"p": 1}, n_workers=3,
                                       strategy=STRATEGY_MAJORITY, retry_failed=0, worker_list=WORKERS))


def test_parallel_timeouts_do_not_accumulate():
    orch, _ = _orch(delay=0.3)
    t = time.monotonic()
    rep = _submit(orch)
    assert time.monotonic() - t < 0.7          # تسلسلي ≈ 0.9
    assert rep["ok"] and rep["success_count"] == 3


def test_order_and_task_ids_preserved():
    orch, _ = _orch(delay=0.05)
    rep = _submit(orch)
    assert [a["worker"] for a in rep["all_results"]] == ["w1", "w2", "w3"]
    ids = [a["task_id"] for a in rep["all_results"]]
    assert len(set(ids)) == 3 and all(f"_w{i}_" in ids[i] for i in range(3))


def test_one_worker_exception_does_not_sink_others():
    orch, _ = _orch(delay=0.01, fail=("w2",))
    rep = _submit(orch)
    by = {a["worker"]: a for a in rep["all_results"]}
    assert by["w2"]["ok"] is False and "RuntimeError" in by["w2"]["error"]
    assert by["w1"]["ok"] and by["w3"]["ok"] and rep["ok"]
    assert orch.node.rep["w2"] == -1            # العامل المعطوب يُحاسَب كالسابق


def test_env_switch_restores_sequential(monkeypatch):
    monkeypatch.setenv("NSM_ORCH_PARALLEL", "0")
    orch, started = _orch(delay=0.1)
    assert orch.parallel_dispatch is False
    t = time.monotonic()
    _submit(orch)
    assert time.monotonic() - t >= 0.29
    assert started == ["w1", "w2", "w3"]


# ── إعادة محاولة مبكرة: البديل يبدأ فور فشل أي عامل ───────────────────────────
W5 = [{"peer_id": f"w{i}", "host": "h", "port": i} for i in range(1, 6)]
ALT = [{"peer_id": "r1", "host": "h", "port": 91}, {"peer_id": "r2", "host": "h", "port": 92}]


def _early_orch(fails, slow=0.5, errors=None):
    """w في fails يفشل فوراً (0.01ث)؛ البقية بطيئة وناجحة. يسجّل زمن بدء كل عامل."""
    orch = MeshJobOrchestrator(FakeNode())
    orch._rank_workers = lambda **kw: W5 + ALT  # type: ignore
    starts, t0 = {}, time.monotonic()
    errors = errors or {}

    async def fake(worker, kind, payload, timeout):
        wid = worker["peer_id"]
        starts[wid] = time.monotonic() - t0
        await asyncio.sleep(0.01 if wid in fails else (0.01 if wid.startswith("r") else slow))
        ok = wid not in fails
        return {"ok": ok, "worker": wid, "task_id": payload["task_id"], "acked": True, "rtt_ms": 1,
                "error": None if ok else errors.get(wid, "timeout"),
                "result": {"ok": True, "output": "same"} if ok else None, "digest": "d" if ok else None}

    orch._dispatch_one = fake  # type: ignore
    return orch, starts


def _submit5(orch, retry_failed=1):
    return asyncio.run(orch.submit_job("inference_request", {"p": 1}, n_workers=5,
                                       strategy=STRATEGY_MAJORITY, retry_failed=retry_failed,
                                       worker_list=W5))


def test_retry_starts_without_waiting_for_slowest():
    orch, starts = _early_orch(fails={"w1"}, slow=0.5)
    t = time.monotonic()
    rep = _submit5(orch)
    assert starts["r1"] < 0.2                      # القديم: بعد ≈0.5ث (انتظار الأبطأ)
    assert time.monotonic() - t < 0.8
    assert rep["retries_done"] == 1 and rep["success_count"] == 5
    assert [a["worker"] for a in rep["all_results"]] == ["w1", "w2", "w3", "w4", "w5", "r1"]
    assert rep["all_results"][-1]["retry_of"] == rep["all_results"][0]["task_id"]


def test_retry_limit_respected():
    orch, starts = _early_orch(fails={"w1", "w2", "w3"})
    rep = _submit5(orch, retry_failed=2)
    assert rep["retries_done"] == 2 and set(starts) >= {"r1", "r2"}
    assert len([a for a in rep["all_results"] if a.get("retry_of")]) == 2


def test_non_retryable_error_not_retried():
    orch, starts = _early_orch(fails={"w1"}, errors={"w1": "duplicate_rejected"})
    rep = _submit5(orch)
    assert rep["retries_done"] == 0 and "r1" not in starts


def test_sequential_mode_still_retries_after_all(monkeypatch):
    monkeypatch.setenv("NSM_ORCH_PARALLEL", "0")
    orch, starts = _early_orch(fails={"w1"}, slow=0.05)
    rep = _submit5(orch)
    assert rep["retries_done"] == 1 and starts["r1"] > starts["w5"]


def test_failed_retry_chains_to_next_alternate():
    """فشل البديل نفسه يستهلك محاولة لكن لا يُعطّل ميزانية retry_failed: يُطلق بديل تالٍ."""
    first = [{"peer_id": "w1", "host": "h", "port": 1}, {"peer_id": "w2", "host": "h", "port": 2}]
    alts = [{"peer_id": f"a{i}", "host": "h", "port": 10 + i} for i in (1, 2)]
    orch = MeshJobOrchestrator(FakeNode())
    orch._rank_workers = lambda **kw: first + alts  # type: ignore
    bad = {"w1", "a1"}

    async def fake(worker, kind, payload, timeout):
        wid = worker["peer_id"]
        await asyncio.sleep(0.01)
        if wid in bad:
            return {"ok": False, "worker": wid, "task_id": payload["task_id"], "error": "boom",
                    "rtt_ms": 1, "result": None, "digest": None}
        return {"ok": True, "worker": wid, "task_id": payload["task_id"], "acked": True, "rtt_ms": 1,
                "error": None, "result": {"ok": True, "output": "same"}, "digest": "d"}

    orch._dispatch_one = fake  # type: ignore
    rep = asyncio.run(orch.submit_job("inference_request", {"p": 1}, n_workers=2,
                                      strategy=STRATEGY_MAJORITY, retry_failed=2, quorum=2,
                                      worker_list=first))
    assert rep["retries_done"] == 2
    assert rep["ok"] and rep["quorum_met"]
    assert {a["worker"] for a in rep["all_results"]} == {"w1", "w2", "a1", "a2"}
