# -*- coding: utf-8 -*-
"""submit_with_failover: دفتر السمعة ثانوي — فشله لا يُسقط مهمة ناجحة ولا يكرّر تنفيذها،
ورفض ناتج عن المهمة نفسها لا يُحتسب على العامل، ولا مكافأة لعامل بلا معرّف."""
import asyncio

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
    rep, calls = [], []
    state = {"rep_raises": False}

    def update_reputation(nid, delta=1, reason=""):
        if state["rep_raises"]:
            raise OSError("state file locked")
        rep.append((nid, delta, reason))

    monkeypatch.setattr(node, "update_reputation", update_reputation)

    def behave(plan):
        """plan: peer -> dict الردّ الحرفي لـ dispatch_mesh_task."""
        async def fake(host, port, kind, payload, target_id=None, **kw):
            calls.append(target_id)
            return plan[target_id]
        monkeypatch.setattr(node, "dispatch_mesh_task", fake)

    return health, behave, rep, calls, state, workers


OK = {"ok": True, "result": {"ok": True}}
BAD = {"ok": False, "result": {"ok": False}}
DEFECT = {"ok": False, "error": "duplicate_rejected", "result": {"ok": False, "error": "duplicate_rejected"}}


def _run(health, **kw):
    return asyncio.run(health.submit_with_failover("map", {"x": 1}, prefer_local_fallback=False, **kw))


# ---------- المسار التسلسلي ----------

def test_sequential_success_survives_reputation_failure_without_duplicate_dispatch(setup):
    health, behave, rep, calls, state, _ = setup
    behave({"w1": OK, "w2": OK, "w3": OK})
    state["rep_raises"] = True
    out = _run(health)
    assert out["ok"] and out["mode"] == "failover_remote" and out["worker"] == "w1"
    assert calls == ["w1"]                      # لا إرسال ثانٍ لنفس المهمة بعد نجاحها


def test_sequential_penalty_failure_does_not_abort_failover(setup):
    health, behave, rep, calls, state, _ = setup
    behave({"w1": BAD, "w2": OK, "w3": OK})
    state["rep_raises"] = True
    out = _run(health)
    assert out["ok"] and out["worker"] == "w2" and calls == ["w1", "w2"]


def test_sequential_task_defect_is_not_charged_to_worker(setup):
    health, behave, rep, calls, _, _ = setup
    behave({"w1": DEFECT, "w2": OK, "w3": OK})
    out = _run(health)
    assert out["ok"] and out["worker"] == "w2"
    assert ("w1", -1, "failover_worker_down") not in rep


def test_sequential_real_worker_failure_is_still_penalised(setup):
    health, behave, rep, calls, _, _ = setup
    behave({"w1": BAD, "w2": OK, "w3": OK})
    _run(health)
    assert ("w1", -1, "failover_worker_down") in rep and ("w2", 1, "failover_success") in rep


def test_worker_without_peer_id_is_not_rewarded_as_unknown(setup, monkeypatch):
    health, behave, rep, calls, _, _ = setup
    monkeypatch.setattr(health, "rank_workers", lambda **kw: [{"peer_id": None, "host": "h", "port": 1}])
    behave({None: OK})
    out = _run(health)
    assert out["ok"]
    assert not any(r[0] == "unknown" for r in rep)


# ---------- مسار hedged ----------

def test_hedged_success_survives_reputation_failure(setup):
    health, behave, rep, calls, state, _ = setup
    behave({"w1": OK, "w2": OK, "w3": OK})
    state["rep_raises"] = True
    out = _run(health, hedge_after_s=0.05)
    assert out["ok"] and out["mode"] == "failover_remote_hedged"


def test_hedged_penalty_failure_does_not_escape(setup):
    health, behave, rep, calls, state, _ = setup
    behave({"w1": BAD, "w2": OK, "w3": OK})
    state["rep_raises"] = True
    out = _run(health, hedge_after_s=0.05)
    assert out["ok"] and out["worker"] == "w2"


def test_hedged_task_defect_is_not_charged_to_worker(setup):
    health, behave, rep, calls, _, _ = setup
    behave({"w1": DEFECT, "w2": OK, "w3": OK})
    out = _run(health, hedge_after_s=0.05)
    assert out["ok"]
    assert ("w1", -1, "failover_worker_down") not in rep
