# -*- coding: utf-8 -*-
"""hedged failover: عامل ثانٍ بعد مهلة قصيرة، أول نجاح يفوز، الخاسر يُلغى بلا عقوبة."""
import asyncio
import time

import pytest

import ai.living_mesh as lm
from ai.node_health_layer import NodeHealthLayer


@pytest.fixture
def setup(tmp_path, monkeypatch):
    node = lm.LivingMeshNode(node_id="coord", host="127.0.0.1", port=1, data_dir=str(tmp_path))
    health = NodeHealthLayer(node)
    workers = [{"peer_id": p, "host": p, "port": 443, "selection_score": 100 - i}
               for i, p in enumerate(("w1", "w2", "w3"))]
    monkeypatch.setattr(health, "rank_workers", lambda **kw: list(workers))
    rep, calls, cancelled = [], [], []
    monkeypatch.setattr(node, "update_reputation", lambda nid, delta=1, reason="": rep.append((nid, delta, reason)))

    def behave(plan):
        async def fake(host, port, kind, payload, target_id=None, **kw):
            calls.append(target_id)
            delay, ok = plan[target_id]
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                cancelled.append(target_id)
                raise
            return {"ok": ok, "result": {"ok": ok}}
        monkeypatch.setattr(node, "dispatch_mesh_task", fake)

    return health, behave, rep, calls, cancelled


def _run(health, **kw):
    return asyncio.run(health.submit_with_failover("map", {"x": 1}, prefer_local_fallback=False, **kw))


def test_slow_first_loses_to_hedged_second(setup):
    health, behave, rep, calls, cancelled = setup
    behave({"w1": (2.0, True), "w2": (0.01, True), "w3": (0.01, True)})
    t = time.monotonic()
    out = _run(health, hedge_after_s=0.05)
    assert time.monotonic() - t < 1.0
    assert out["ok"] and out["mode"] == "failover_remote_hedged" and out["worker"] == "w2"
    assert cancelled == ["w1"] and calls == ["w1", "w2"]
    assert rep == [("w2", 1, "failover_success")]   # الخاسر المُلغى بلا عقوبة


def test_fast_failure_launches_next_immediately(setup):
    health, behave, rep, calls, _ = setup
    behave({"w1": (0.0, False), "w2": (0.01, True), "w3": (0.0, True)})
    t = time.monotonic()
    out = _run(health, hedge_after_s=5.0)      # لو انتظر المهلة لتأخر 5ث
    assert time.monotonic() - t < 1.0
    assert out["worker"] == "w2" and calls == ["w1", "w2"]
    assert ("w1", -1, "failover_worker_down") in rep


def test_all_fail_is_exhausted(setup):
    health, behave, rep, calls, _ = setup
    behave({"w1": (0.0, False), "w2": (0.0, False), "w3": (0.0, False)})
    out = _run(health, hedge_after_s=0.05, max_attempts=3)
    assert out["ok"] is False and out["mode"] == "failover_exhausted" and out["attempts"] == 3
    assert sorted(calls) == ["w1", "w2", "w3"]


def test_default_is_still_sequential(setup):
    health, behave, rep, calls, _ = setup
    behave({"w1": (0.0, False), "w2": (0.0, True), "w3": (0.0, True)})
    out = _run(health)
    assert out["mode"] == "failover_remote" and out["worker"] == "w2" and calls == ["w1", "w2"]


def test_cancelled_dispatch_not_recorded_as_worker_failure(tmp_path, monkeypatch):
    node = lm.LivingMeshNode(node_id="c", host="127.0.0.1", port=1, data_dir=str(tmp_path))
    seen = []
    monkeypatch.setattr(node, "record_dispatch_outcome", lambda *a, **k: seen.append(a))

    async def slow(*a, **k):
        await asyncio.sleep(5)

    monkeypatch.setattr(node, "_dispatch_mesh_task_raw", slow)

    async def go():
        t = asyncio.ensure_future(node.dispatch_mesh_task("h", 1, "map", {}))
        await asyncio.sleep(0.02)
        t.cancel()
        await asyncio.gather(t, return_exceptions=True)

    asyncio.run(go())
    assert seen == []
