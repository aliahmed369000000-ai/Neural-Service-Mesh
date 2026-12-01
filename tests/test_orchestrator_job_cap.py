# -*- coding: utf-8 -*-
"""سقف سجل المهام في المُنسِّق: لا نمو بلا حد في عقدة طويلة العمر، والأقدم يُقلَّم أولاً."""
import asyncio

from ai.mesh_job_orchestrator import MeshJobOrchestrator


class FakeNode:
    node_id = "orch"

    def _get_active_peers_list(self, require_capabilities=None):
        return [{"id": "w1", "host": "h1", "port": 1, "capabilities": ["text"]}]

    def get_reputation(self, p=None):
        return {"score": 0}

    async def request_from_peer(self, host, port, kind, data, timeout=12.0):
        return {"ok": True, "acked": True, "result": {"ok": True}, "mode": "rpc"}


def test_cap_evicts_oldest(monkeypatch):
    monkeypatch.setenv("NSM_ORCH_MAX_JOBS", "3")
    orch = MeshJobOrchestrator(FakeNode())
    ids = []
    for _ in range(7):
        rep = asyncio.run(orch.submit_job("k", {}, n_workers=1))
        ids.append(rep["job_id"])
    assert len(orch._jobs) == 3
    assert list(orch._jobs) == ids[-3:]
    assert orch.get_job(ids[0]) is None
    assert orch.get_job(ids[-1]) is not None


def test_cap_zero_disables(monkeypatch):
    monkeypatch.setenv("NSM_ORCH_MAX_JOBS", "0")
    orch = MeshJobOrchestrator(FakeNode())
    for _ in range(5):
        asyncio.run(orch.submit_job("k", {}, n_workers=1))
    assert len(orch._jobs) == 5


def test_no_workers_path_also_capped(monkeypatch):
    monkeypatch.setenv("NSM_ORCH_MAX_JOBS", "2")
    node = FakeNode()
    node._get_active_peers_list = lambda require_capabilities=None: []
    orch = MeshJobOrchestrator(node)
    for _ in range(5):
        asyncio.run(orch.submit_job("k", {}, n_workers=1))
    assert len(orch._jobs) == 2


def test_jobs_status_reports_stored_and_cap(monkeypatch):
    monkeypatch.setenv("NSM_ORCH_MAX_JOBS", "2")
    orch = MeshJobOrchestrator(FakeNode())
    assert orch.jobs_status() == {"stored": 0, "max": 2}
    for _ in range(4):
        asyncio.run(orch.submit_job("k", {}, n_workers=1))
    assert orch.jobs_status() == {"stored": 2, "max": 2}
