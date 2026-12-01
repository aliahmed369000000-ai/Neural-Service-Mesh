# -*- coding: utf-8 -*-
"""تطبيع retry_failed: قيم HTTP/JSON التالفة لا تُسقط المهمة، و0 يعطّل الإعادة، و"auto" يصل من HTTP."""
import asyncio

import pytest

from ai.mesh_job_orchestrator import MeshJobOrchestrator, STRATEGY_MAJORITY

WORKERS = [{"peer_id": f"w{i}", "host": "h", "port": i} for i in (1, 2, 3)]


class FakeNode:
    node_id = "orch"

    def __init__(self):
        self.rep = {}

    def get_reputation(self, pid=None):
        return {"score": self.rep.get(pid, 0)}

    def update_reputation(self, pid, delta=1, reason=""):
        self.rep[pid] = self.rep.get(pid, 0) + int(delta)


def _orch():
    orch = MeshJobOrchestrator(FakeNode())

    async def fake(worker, kind, payload, timeout):
        wid = worker["peer_id"]
        return {"ok": True, "worker": wid, "task_id": payload["task_id"], "acked": True, "rtt_ms": 1,
                "error": None, "result": {"ok": True, "output": "same"}, "digest": "d"}

    orch._dispatch_one = fake  # type: ignore
    return orch


@pytest.mark.parametrize("value,expected", [
    (0, 0), (1, 1), (2, 2), (5, 5),
    (-3, 0),            # سالب ⇒ 0 (لا إعادة)
    (2.9, 2),           # عشري ⇒ يُقطع
    ("2", 2), (" 3 ", 3), ("0", 0),
    (None, 1), (True, 1), (False, 1),                  # bool ليس رقماً
    ("abc", 1), ("", 1), ([], 1), ({}, 1),
    (float("nan"), 1), (float("inf"), 1), ("nan", 1), ("inf", 1),
])
def test_resolve_retry_budget_values(value, expected):
    assert _orch()._resolve_retry_budget(value, WORKERS) == expected


def test_resolve_retry_budget_auto_any_case():
    o = _orch()
    auto = o._auto_retry_budget(WORKERS)
    assert o._resolve_retry_budget("auto", WORKERS) == auto
    assert o._resolve_retry_budget(" AUTO ", WORKERS) == auto


@pytest.mark.parametrize("bad", [None, "abc", float("nan"), True, [], "inf"])
def test_submit_job_survives_garbage_retry_failed(bad):
    rep = asyncio.run(_orch().submit_job(
        "inference_request", {"p": 1}, n_workers=3, strategy=STRATEGY_MAJORITY,
        retry_failed=bad, worker_list=WORKERS))
    assert rep["ok"] is True
    assert rep["retry_budget"] == 1     # الافتراضي القديم يُسجَّل للتدقيق


def test_submit_job_zero_disables_retries_and_is_reported():
    rep = asyncio.run(_orch().submit_job(
        "inference_request", {"p": 1}, n_workers=3, strategy=STRATEGY_MAJORITY,
        retry_failed=0, worker_list=WORKERS))
    assert rep["retry_budget"] == 0


class _Req:
    def __init__(self, body):
        self._body = body
        self.app = {}

    async def json(self):
        return self._body


class _FakeHealth:
    def __init__(self):
        self.kwargs = None

    async def submit_job(self, kind, payload=None, **kwargs):
        self.kwargs = kwargs
        return {"ok": True}


def _call_handler(extra):
    pytest.importorskip("aiohttp")
    from ai.node_launcher import handle_submit_job
    req = _Req({"kind": "inference_request", **extra})
    health = _FakeHealth()
    req.app = {"health": health}
    asyncio.run(handle_submit_job(req))
    return health.kwargs


def test_http_handler_preserves_zero():
    assert _call_handler({"retry_failed": 0})["retry_failed"] == 0


def test_http_handler_passes_auto():
    assert _call_handler({"retry_failed": "auto"})["retry_failed"] == "auto"


def test_http_handler_defaults_to_one_when_absent():
    assert _call_handler({})["retry_failed"] == 1
