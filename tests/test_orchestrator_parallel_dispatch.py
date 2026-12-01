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


# ── retry_failed="auto": ميزانية الإعادة من موثوقية العمال (neural_score) ─────────────
import math  # noqa: E402

import pytest  # noqa: E402


class ScoredNode(FakeNode):
    """FakeNode + neural_score(peer_id, rep_map) كما في LivingMeshNode."""

    def __init__(self, scores=None, raises=False):
        super().__init__()
        self._scores = scores or {}
        self._raises = raises

    def neural_score(self, peer_id, rep_all=None):
        if self._raises:
            raise RuntimeError("advisor down")
        return self._scores.get(peer_id)


def _ws(*scores):
    return [{"peer_id": f"w{i}", "host": "h", "port": i + 1, "neural_score": s}
            for i, s in enumerate(scores)]


def test_auto_budget_healthy_workers_keeps_default_of_one():
    orch = MeshJobOrchestrator(FakeNode())
    assert orch._auto_retry_budget(_ws(0.95, 0.95, 0.95)) == 1   # 0.15 فشل متوقَّع → الحدّ الأدنى 1


def test_auto_budget_scales_with_expected_failures_and_is_capped(monkeypatch):
    monkeypatch.delenv("NSM_ORCH_AUTO_RETRY_MAX", raising=False)
    orch = MeshJobOrchestrator(FakeNode())
    assert orch._auto_retry_budget(_ws(0.5, 0.5)) == 1            # 1.0 → 1 (لا قفزة بسبب خطأ فاصلة عائمة)
    assert orch._auto_retry_budget(_ws(0.3, 0.3)) == 2            # 1.4 → 2
    assert orch._auto_retry_budget(_ws(0.2, 0.2, 0.2)) == 3       # 2.4 → 3
    assert orch._auto_retry_budget(_ws(0.0, 0.0, 0.0, 0.0, 0.0)) == 3   # 5 → سقف 3
    monkeypatch.setenv("NSM_ORCH_AUTO_RETRY_MAX", "2")
    assert orch._auto_retry_budget(_ws(0.0, 0.0, 0.0, 0.0, 0.0)) == 2
    monkeypatch.setenv("NSM_ORCH_AUTO_RETRY_MAX", "garbage")      # قيمة تالفة → السقف الافتراضي لا استثناء
    assert orch._auto_retry_budget(_ws(0.0, 0.0, 0.0, 0.0, 0.0)) == 3


def test_auto_budget_unknown_scores_are_neutral():
    orch = MeshJobOrchestrator(FakeNode())          # لا neural_score في العقدة ولا في العمال
    assert orch._auto_retry_budget(_ws(None, None, None)) == 2    # 3 × 0.5 = 1.5 → 2
    assert orch._auto_retry_budget([]) == 1


def test_auto_budget_falls_back_to_node_neural_score():
    node = ScoredNode({"w0": 0.1, "w1": 0.1, "w2": 0.1})
    orch = MeshJobOrchestrator(node)
    assert orch._auto_retry_budget(_ws(None, None, None)) == 3    # 2.7 → 3
    # وقيمة العامل نفسه تسبق العقدة
    assert orch._auto_retry_budget(_ws(1.0, 1.0, 1.0)) == 1


@pytest.mark.parametrize("bad", [True, False, float("nan"), float("inf"), "0.9", [0.9]])
def test_auto_budget_ignores_malformed_scores(bad):
    orch = MeshJobOrchestrator(FakeNode())
    assert orch._auto_retry_budget(_ws(bad, bad)) == 1            # كلاهما "مجهول" 0.5 → 1.0 → 1


def test_auto_budget_clamps_out_of_range_and_survives_advisor_errors():
    orch = MeshJobOrchestrator(FakeNode())
    assert orch._auto_retry_budget(_ws(5.0, -2.0)) == 1           # 5.0→1 (فشل 0) و−2→0 (فشل 1) = 1
    orch = MeshJobOrchestrator(ScoredNode(raises=True))
    assert orch._auto_retry_budget(_ws(None, None)) == 1          # المستشار معطوب → مجهول، لا استثناء


def _auto_job(scores, retry_failed):
    """عاملان أوّلان يفشلان دائماً، وبديلان سليمان؛ نصاب 2 بأغلبية."""
    first = [{"peer_id": f"w{i + 1}", "host": "h", "port": i + 1, "neural_score": s}
             for i, s in enumerate(scores)]
    alts = [{"peer_id": f"a{i}", "host": "h", "port": 10 + i} for i in (1, 2)]
    orch = MeshJobOrchestrator(FakeNode())
    orch._rank_workers = lambda **kw: first + alts  # type: ignore

    async def fake(worker, kind, payload, timeout):
        wid = worker["peer_id"]
        await asyncio.sleep(0.01)
        if wid.startswith("w"):
            return {"ok": False, "worker": wid, "task_id": payload["task_id"], "error": "boom",
                    "rtt_ms": 1, "result": None, "digest": None}
        return {"ok": True, "worker": wid, "task_id": payload["task_id"], "acked": True, "rtt_ms": 1,
                "error": None, "result": {"ok": True, "output": "same"}, "digest": "d"}

    orch._dispatch_one = fake  # type: ignore
    return asyncio.run(orch.submit_job("inference_request", {"p": 1}, n_workers=2,
                                       strategy=STRATEGY_MAJORITY, retry_failed=retry_failed,
                                       quorum=2, worker_list=first))


def test_submit_job_auto_retries_more_for_unreliable_workers():
    rep = _auto_job((0.3, 0.3), "auto")             # 1.4 → ميزانية 2: يُعاد العاملان كلاهما
    assert rep["retry_budget"] == 2 and rep["retries_done"] == 2
    assert rep["ok"] and rep["quorum_met"]


def test_submit_job_explicit_int_is_unchanged():
    rep = _auto_job((0.3, 0.3), 1)                  # الصريح لا يتأثر بالموثوقية
    assert rep["retry_budget"] == 1 and rep["retries_done"] == 1
    assert not rep["ok"] and rep["error"] == "quorum_not_met"


def test_submit_job_auto_with_healthy_workers_matches_default():
    rep = _auto_job((0.95, 0.95), "auto")
    assert rep["retry_budget"] == 1 and rep["retries_done"] == 1
