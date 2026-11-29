# -*- coding: utf-8 -*-
"""إرسال مهمة بلا نتيجة لا يُعلَن نجاحاً، ومهلة الاستدلال لا تقطع النموذج البطيء."""
import asyncio
import json

import pytest

import ai.living_mesh as lm
from ai import mesh_task_protocol as mt
from ai.node_launcher import handle_control_task
from ai.task_timeouts import remote_task_timeout


@pytest.fixture
def node(tmp_path, monkeypatch):
    for k in ("NSM_TASK_TIMEOUT_SEC", "NSM_LOCAL_LLM_URL", "NSM_LOCAL_TIMEOUT_SEC"):
        monkeypatch.delenv(k, raising=False)
    return lm.LivingMeshNode(node_id="coord", host="127.0.0.1", port=1, data_dir=str(tmp_path))


def _wire(monkeypatch, node, rpc, relay_ok=True):
    seen = {"relay": 0, "outcomes": []}

    async def fake_rpc(*a, **k):
        return dict(rpc)

    async def fake_relay(*a, **k):
        seen["relay"] += 1
        return {"ok": relay_ok, "mode": "direct"}

    monkeypatch.setattr(node, "request_from_peer", fake_rpc)
    monkeypatch.setattr(node, "send_to_peer_with_relay", fake_relay)
    monkeypatch.setattr(node, "record_dispatch_outcome",
                        lambda h, p, ok, ms=None, target_id=None: seen["outcomes"].append(ok))
    return seen


def _go(node):
    return asyncio.run(node.dispatch_mesh_task("h", 2, mt.KIND_REASONING, {}))


def test_acked_timeout_is_not_resent_and_is_failure(node, monkeypatch):
    seen = _wire(monkeypatch, node, {"ok": False, "acked": True, "result": None, "error": "timeout"})
    out = _go(node)
    assert out["ok"] is False and out["error"] == "timeout"
    assert seen == {"relay": 0, "outcomes": [False]}


def test_relay_delivery_is_not_task_success(node, monkeypatch):
    seen = _wire(monkeypatch, node, {"ok": False, "acked": False, "result": None, "error": "connection_closed"})
    out = _go(node)
    assert out["ok"] is False and out["delivered"] is True and out["error"] == "connection_closed"
    assert seen == {"relay": 1, "outcomes": [False]}


@pytest.mark.parametrize("error,expected", [
    ("live_llm_unavailable", [False]),
    ("duplicate_rejected", []),
    ("missing_capabilities", []),
])
def test_worker_failure_scoring(node, monkeypatch, error, expected):
    seen = _wire(monkeypatch, node, {"ok": False, "acked": True, "result": {"ok": False, "error": error}, "error": None})
    _go(node)
    assert seen["outcomes"] == expected


def test_success_is_still_success(node, monkeypatch):
    seen = _wire(monkeypatch, node, {"ok": True, "acked": True, "result": {"ok": True}, "error": None})
    assert _go(node)["ok"] is True and seen["outcomes"] == [True]


def test_reasoning_timeouts(monkeypatch):
    for k in ("NSM_TASK_TIMEOUT_SEC", "NSM_LOCAL_LLM_URL", "NSM_LOCAL_TIMEOUT_SEC"):
        monkeypatch.delenv(k, raising=False)
    assert remote_task_timeout(mt.KIND_REASONING, 15.0) == 90.0
    assert remote_task_timeout(mt.KIND_REASONING, 120.0) == 120.0
    assert remote_task_timeout("predict", 15.0) == 15.0
    monkeypatch.setenv("NSM_LOCAL_LLM_URL", "http://x")
    assert remote_task_timeout(mt.KIND_REASONING, 15.0) == 200.0


@pytest.mark.parametrize("params,expected", [({}, 90.0), ({"timeout_s": 7}, 7.0)])
def test_control_timeout_and_failed_nodes(monkeypatch, params, expected):
    for k in ("NSM_TASK_TIMEOUT_SEC", "NSM_LOCAL_LLM_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NSM_CONTROL_TOKEN", "t")
    used = []

    class Mesh:
        def _load_state(self):
            return {"nodes": {i: {"host": i, "port": 443, "public_key": "PK"} for i in ("a", "b")}}

        def _public_key_for_id(self, _):
            return b"PK"

        async def dispatch_mesh_task(self, host, port, kind, data, target_id=None, timeout=None):
            used.append(timeout)
            if target_id == "a":
                return {"ok": True, "result": {"ok": True, "live_llm": True, "provider": "groq", "answer": "x"}}
            return {"ok": False, "acked": True, "result": None, "error": "timeout"}

    class Req:
        app = {"node": Mesh()}
        headers = {"X-NSM-Control-Token": "t"}

        async def json(self):
            return {"kind": "reasoning_benchmark", "targets": ["a", "b"], "dry_run": False,
                    "parameters": {"prompt": "س", **params}}

    out = json.loads(asyncio.run(handle_control_task(Req())).body)
    assert used == [expected, expected]
    assert out["ok"] is False
    assert out["aggregate"]["failed"] == [{"node": "b", "error": "timeout"}]
    assert out["aggregate"]["reports"][0]["node"] == "a"
