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
            report, remote_status = asyncio.run(self._run_live_pair(Path(tmp)))
        self.assertEqual(report["peer_count"], 1, report)
        self.assertEqual(report["acknowledged"], 1, report)
        self.assertTrue(report["within_one_second"], report)
        self.assertLess(report["elapsed_ms"], 1000, report)
        self.assertEqual(remote_status["height"], 1, remote_status)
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

            # تعارف ثنائي يبادل مفاتيح RSA اللازمة لتوقيع وتشفير كتل الشبكة.
            self.assertTrue(await nodes[0].request_peers(HOST, ports[1], retries=2))
            self.assertTrue(await nodes[1].request_peers(HOST, ports[0], retries=2))

            block = pc.mine_block(
                services[0].pow_node.chain,
                "pow_test_a",
                now_fn=lambda: params.genesis_time + 100,
            )
            self.assertIsNotNone(block)
            self.assertIn(services[0].pow_node.chain.add_block(block), ("added", "reorg"))

            report = await services[0].broadcast_block(block.to_dict())
            # امنح بثّ الغوسيب العكسي (الذي يوقفه duplicate) فرصة لينتهي قبل التنظيف.
            await asyncio.sleep(0.05)
            return report, services[1].status()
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
