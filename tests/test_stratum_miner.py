# -*- coding: utf-8 -*-
import hashlib
import json
import os
import socketserver
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import stratum_miner as sm  # noqa: E402

ADDR = "bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq"
EN1 = "08000002"
JOB = {"job_id": "j1", "prevhash": "00" * 31 + "ab", "coinb1": "01000000" + "11" * 20, "coinb2": "22" * 12,
       "merkle_branch": ["33" * 32, "44" * 32], "version": "20000000", "nbits": "1d00ffff",
       "ntime": "65000000", "clean": True}
DIFF = 1e-6          # ≈ 4096 هاش/حصة


def _dsha(b):
    return hashlib.sha256(hashlib.sha256(b).digest()).digest()


def _reference_header(job, en1, en2, nonce):
    """تنفيذ مستقل لبناء الترويسة من مواصفات Stratum (للتحقق المتبادل مع المُعدِّن)."""
    cb = bytes.fromhex(job["coinb1"]) + bytes.fromhex(en1) + bytes.fromhex(en2) + bytes.fromhex(job["coinb2"])
    root = _dsha(cb)
    for b in job["merkle_branch"]:
        root = _dsha(root + bytes.fromhex(b))
    words = [bytes.fromhex(job["prevhash"])[i:i + 4] for i in range(0, 32, 4)]
    prev = b"".join(w[::-1] for w in words)
    le = lambda hx: bytes.fromhex(hx)[::-1]
    return le(job["version"]) + prev + root + le(job["ntime"]) + le(job["nbits"]) + nonce.to_bytes(4, "little")


class MockPool(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self):
        self.accepted, self.rejected = [], []
        super().__init__(("127.0.0.1", 0), _Handler)


class _Handler(socketserver.StreamRequestHandler):
    def send(self, obj):
        self.wfile.write((json.dumps(obj) + "\n").encode())

    def handle(self):
        pool = self.server
        for line in self.rfile:
            m = json.loads(line)
            if m["method"] == "mining.subscribe":
                self.send({"id": m["id"], "result": [[["mining.notify", "1"]], EN1, 4], "error": None})
            elif m["method"] == "mining.authorize":
                self.send({"id": m["id"], "result": True, "error": None})
                self.send({"id": None, "method": "mining.set_difficulty", "params": [DIFF]})
                self.send({"id": None, "method": "mining.notify", "params": [
                    JOB["job_id"], JOB["prevhash"], JOB["coinb1"], JOB["coinb2"], JOB["merkle_branch"],
                    JOB["version"], JOB["nbits"], JOB["ntime"], True]})
            elif m["method"] == "mining.submit":
                user, job_id, en2, ntime, nonce_hex = m["params"]
                h = _dsha(_reference_header(JOB, EN1, en2, int(nonce_hex, 16)))
                ok = job_id == JOB["job_id"] and int.from_bytes(h, "little") <= int(sm.DIFF1_TARGET / DIFF)
                (pool.accepted if ok else pool.rejected).append((user, en2, nonce_hex))
                self.send({"id": m["id"], "result": ok, "error": None if ok else [23, "low difficulty", None]})


class TestPrimitives(unittest.TestCase):
    def test_header_prefix_matches_reference(self):
        for en2 in ("00000000", "0000002a"):
            ref = _reference_header(JOB, EN1, en2, 12345)
            self.assertEqual(sm.build_header_prefix(JOB, EN1, en2), ref[:76])
            self.assertEqual(len(ref), 80)

    def test_share_target(self):
        self.assertEqual(sm.share_target(1), 0xFFFF << 208)
        self.assertEqual(sm.share_target(2), (0xFFFF << 208) // 2)
        with self.assertRaises(ValueError):
            sm.share_target(0)

    def test_address_validation(self):
        for ok in ("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa", ADDR, ADDR.upper(),
                   "bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqzk5jj0"):
            self.assertTrue(sm.valid_btc_address(ok), ok)
        for bad in ("", "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNb", ADDR[:-1] + "p", "0xde0B295669a9FD93d5F28D9Ec85E40f4cb697BAe",
                    "tb1qw508d6qejxtdg4y5r3zarvary0c5xw7kxpjzsx"):
            self.assertFalse(sm.valid_btc_address(bad), bad)


class TestGuards(unittest.TestCase):
    def test_refuses_on_blocked_platforms(self):
        with mock.patch.dict(os.environ, {"COLAB_GPU": "1"}):
            self.assertEqual(sm.main(["--pool", "stratum+tcp://x:1", "--address", ADDR, "--confirm-own-hardware"]), 2)
        with mock.patch.dict(os.environ, {"STREAMLIT_RUNTIME_ENV": "cloud"}):
            self.assertEqual(sm.forbidden_platform(), "Streamlit Cloud")

    def test_requires_confirmation_and_valid_address(self):
        env = {k: "" for k in sm._BLOCKED_ENV}
        with mock.patch.dict(os.environ, env), mock.patch.object(sm, "forbidden_platform", return_value=None):
            self.assertEqual(sm.main(["--pool", "stratum+tcp://x:1", "--address", ADDR]), 2)
            self.assertEqual(sm.main(["--pool", "stratum+tcp://x:1", "--address", "nope", "--confirm-own-hardware"]), 2)

    def test_not_a_mesh_task(self):
        from ai import mesh_task_protocol as mt
        self.assertFalse([k for k in mt.ALL_TASK_KINDS if "stratum" in k or "mining" in k])
        self.assertIsNone(mt.dispatch_task("stratum_mine", {"pool": "x"}))


class TestEndToEndAgainstMockPool(unittest.TestCase):
    def test_finds_and_submits_valid_shares(self):
        pool = MockPool()
        threading.Thread(target=pool.serve_forever, daemon=True).start()
        miner = sm.StratumMiner("127.0.0.1", pool.server_address[1], ADDR, "t1", workers=1)
        stop = threading.Event()
        th = threading.Thread(target=lambda: miner.run(stop, log=lambda *a: None), daemon=True)
        th.start()
        deadline = time.time() + 60
        while time.time() < deadline and miner.stats["accepted"] < 3:
            time.sleep(0.2)
        stop.set()
        th.join(timeout=10)
        pool.shutdown()
        self.assertGreaterEqual(miner.stats["accepted"], 3, miner.stats)
        self.assertEqual(miner.stats["rejected"], 0)
        self.assertEqual(pool.rejected, [])
        self.assertTrue(all(u == f"{ADDR}.t1" for u, _, _ in pool.accepted))


if __name__ == "__main__":
    unittest.main()
