# -*- coding: utf-8 -*-
"""اختبارات التعدين وبث كتل PoW بين عقد LivingMesh محلية حقيقية."""
from __future__ import annotations

import asyncio
import json
import socket
import tempfile
import time
import unittest
from pathlib import Path

from aiohttp import web, WSMsgType

from ai import pow_chain as pc
from ai.pow_network import PowNetworkService, pow_mining_enabled
import ai.living_mesh as lm
from ai.living_mesh import LivingMeshNode

HOST = "127.0.0.1"
EASY = 0x2000FFFF


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return int(sock.getsockname()[1])


class _Peer:
    """عقدة وهمية لاختبار دورة التعدين محلياً بلا أقران خارجيين."""
    def __init__(self, node_id: str):
        self.node_id = node_id

    def _get_active_peers_list(self):
        return []


class TestPowNetworkService(unittest.TestCase):
    def test_mining_defaults_on_and_can_be_explicitly_disabled(self):
        self.assertTrue(pow_mining_enabled())
        self.assertTrue(pow_mining_enabled(env_value="yes"))
        self.assertFalse(pow_mining_enabled(env_value="0"))
        self.assertTrue(pow_mining_enabled(cli_override=True, env_value="0"))
        self.assertFalse(pow_mining_enabled(cli_override=False, env_value="1"))

    def test_equal_work_forks_converge_deterministically(self):
        params = pc.ChainParams(genesis_bits=EASY)
        chains = [pc.Chain(params), pc.Chain(params)]
        blocks = [
            pc.mine_block(chain, f"fork_{i}", now_fn=lambda: params.genesis_time + 100)
            for i, chain in enumerate(chains)
        ]
        self.assertTrue(all(block is not None for block in blocks))
        for chain, block in zip(chains, blocks):
            self.assertIn(chain.add_block(block), ("added", "reorg"))
        chains[0].add_block(blocks[1])
        chains[1].add_block(blocks[0])
        expected_tip = min(block.hash() for block in blocks)
        self.assertEqual(chains[0].tip_hash(), expected_tip)
        self.assertEqual(chains[1].tip_hash(), expected_tip)

    def test_miner_waits_for_spacing_after_peer_tip_change(self):
        loop = asyncio.new_event_loop()
        service = PowNetworkService(
            _Peer("pow_spacing"), loop,
            params=pc.ChainParams(genesis_bits=EASY, target_spacing=3),
        )
        try:
            service.start_mining()
            deadline = time.monotonic() + 1.0
            while service.pow_node.chain.height() < 1 and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(service.pow_node.chain.height(), 1)
            peer_block = pc.mine_block(service.pow_node.chain, "remote_peer")
            self.assertIsNotNone(peer_block)
            self.assertIn(service.pow_node.receive_block(peer_block.to_dict(), "remote"), ("added", "reorg"))
            time.sleep(0.2)
            self.assertEqual(service.pow_node.chain.height(), 2)
            self.assertEqual(service.pow_node.stats["mined"], 1)
        finally:
            service.stop_mining()
            loop.close()

    def test_two_independent_miners_find_blocks_in_parallel(self):
        loop = asyncio.new_event_loop()
        services = [
            PowNetworkService(
                _Peer(f"pow_local_{i}"), loop,
                params=pc.ChainParams(genesis_bits=EASY, target_spacing=10),
            )
            for i in range(2)
        ]
        try:
            self.assertTrue(all(service.start_mining() for service in services))
            deadline = time.monotonic() + 1.0
            while any(service.pow_node.chain.height() < 1 for service in services) and time.monotonic() < deadline:
                time.sleep(0.005)
            for service in services:
                service.stop_mining()
            reports = [service.status() for service in services]
            self.assertEqual([report["height"] for report in reports], [1, 1])
            self.assertEqual([report["stats"]["mined"] for report in reports], [1, 1])
            self.assertNotEqual(reports[0]["tip_hash"], reports[1]["tip_hash"])
            self.assertTrue(all(not report["mining_active"] for report in reports))
        finally:
            for service in services:
                service.stop_mining()
            loop.close()

    def test_live_signed_websocket_block_verified_and_acked_within_one_second(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, sync_report, remote_status, source_status = asyncio.run(self._run_live_pair(Path(tmp)))
        self.assertEqual(report["peer_count"], 1, report)
        self.assertEqual(report["acknowledged"], 1, report)
        self.assertTrue(report["within_one_second"], report)
        self.assertLess(report["elapsed_ms"], 1000, report)
        self.assertEqual(sync_report["peer_count"], 1, sync_report)
        self.assertEqual(sync_report["blocks_accepted"], 40, sync_report)
        self.assertEqual(remote_status["height"], 41, remote_status)
        self.assertEqual(remote_status["tip_hash"], source_status["tip_hash"])
        self.assertEqual(remote_status["last_verification"]["status"], "added")
        self.assertLess(remote_status["last_verification"]["verify_ms"], 1000)

    async def _run_live_pair(self, tmp: Path):
        old_living_dir, old_network_state = lm.LIVING_MESH_DIR, lm.NETWORK_STATE
        lm.LIVING_MESH_DIR = tmp / "living_mesh"
        lm.LIVING_MESH_DIR.mkdir(parents=True, exist_ok=True)
        lm.NETWORK_STATE = tmp / "network_state.json"
        params = pc.ChainParams(genesis_bits=EASY, retarget_interval=1000)
        ports = (_free_port(), _free_port())
        data = [tmp / "node_a", tmp / "node_b"]
        nodes = [
            LivingMeshNode("pow_test_a", HOST, ports[0], data_dir=str(data[0])),
            LivingMeshNode("pow_test_b", HOST, ports[1], data_dir=str(data[1])),
        ]
        services = [
            PowNetworkService(n, asyncio.get_running_loop(), params=params, ack_timeout=1.0)
            for n in nodes
        ]
        runners = []
        try:
            for node in nodes:
                node.join_network()
                node.stop_capability_watch()
                node.stop_self_evolution_watch()
                node.stop_peer_sync_watch()

                async def ws_handler(request, owner=node):
                    ws = web.WebSocketResponse()
                    await ws.prepare(request)
                    async for msg in ws:
                        if msg.type == WSMsgType.TEXT:
                            await owner._handle_aiohttp_ws_msg(ws, json.loads(msg.data))
                    return ws

                app = web.Application()
                app.router.add_get("/ws", ws_handler)
                runner = web.AppRunner(app)
                await runner.setup()
                await web.TCPSite(runner, HOST, node.port).start()
                runners.append(runner)

            # المصدر يراكم التاريخ قبل اتصال القرين الثاني، كما في عقدة تنضم متأخرة.
            for stamp in range(100, 140):
                block = pc.mine_block(
                    services[0].pow_node.chain,
                    "pow_test_a",
                    now_fn=lambda stamp=stamp: params.genesis_time + stamp,
                )
                self.assertIsNotNone(block)
                self.assertIn(services[0].pow_node.chain.add_block(block), ("added", "reorg"))

            # تعارف ثنائي يبادل مفاتيح RSA اللازمة لتوقيع وتشفير كتل الشبكة.
            self.assertTrue(await nodes[0].request_peers(HOST, ports[1], retries=2))
            self.assertTrue(await nodes[1].request_peers(HOST, ports[0], retries=2))

            # العقدة المتأخرة تلحق 40 كتلة من السلف المشترك عبر صفحتين.
            sync_report = await services[1].sync_from_peers()
            self.assertEqual(sync_report["blocks_received"], 40, sync_report)
            self.assertEqual(sync_report["peers"][0]["pages"], 2, sync_report)

            block = pc.mine_block(
                services[0].pow_node.chain,
                "pow_test_a",
                now_fn=lambda: params.genesis_time + 140,
            )
            self.assertIsNotNone(block)
            self.assertIn(services[0].pow_node.chain.add_block(block), ("added", "reorg"))
            report = await services[0].broadcast_block(block.to_dict())
            await asyncio.sleep(0.05)
            return report, sync_report, services[1].status(), services[0].status()
        finally:
            for service in services:
                service.stop_mining()
            for node in nodes:
                node.mark_offline()
            for runner in runners:
                await runner.cleanup()
            lm.LIVING_MESH_DIR, lm.NETWORK_STATE = old_living_dir, old_network_state


if __name__ == "__main__":
    unittest.main()
