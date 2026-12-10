# -*- coding: utf-8 -*-
import struct
import unittest

from ai import pow_chain as pc

EASY = 0x2000FFFF          # ≈ 256 هاش/كتلة — اختبارات سريعة


def mk_chain(clock=None, **kw):
    params = pc.ChainParams(genesis_bits=EASY, **kw)
    clock = clock if clock is not None else [params.genesis_time + 1000]
    return pc.Chain(params, now_fn=lambda: clock[0]), clock


def mine_add(chain, miner, clock, txs=()):
    b = pc.mine_block(chain, miner, txs, now_fn=lambda: clock[0])
    clock[0] += 1
    return b, chain.add_block(b)


class TestBitcoinCompat(unittest.TestCase):
    def test_real_bitcoin_genesis_header_verifies(self):
        merkle = bytes.fromhex("4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b")[::-1]
        hdr = pc.BlockHeader(1, b"\x00" * 32, merkle, 1231006505, 0x1D00FFFF, 2083236893)
        self.assertEqual(len(hdr.pack()), 80)
        self.assertEqual(hdr.hash()[::-1].hex(),
                         "000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f")
        self.assertTrue(pc.hash_meets_target(hdr.hash(), pc.bits_to_target(0x1D00FFFF)))
        hdr.nonce += 1                       # أي تغيير في nonce يكسر الإثبات
        self.assertFalse(pc.hash_meets_target(hdr.hash(), pc.bits_to_target(0x1D00FFFF)))

    def test_compact_target_roundtrip(self):
        self.assertEqual(pc.bits_to_target(0x1D00FFFF), 0xFFFF << (8 * (0x1D - 3)))
        for bits in (0x1D00FFFF, 0x1F00FFFF, 0x2000FFFF, 0x1B0404CB):
            self.assertEqual(pc.target_to_bits(pc.bits_to_target(bits)), bits)
        with self.assertRaises(ValueError):
            pc.bits_to_target(0x1D80FFFF)    # سالب

    def test_merkle(self):
        a, b, c = "a", "b", "c"
        ha, hb, hc = (pc.sha256d(x.encode()) for x in (a, b, c))
        self.assertEqual(pc.merkle_root([a]), ha)
        self.assertEqual(pc.merkle_root([a, b]), pc.sha256d(ha + hb))
        self.assertEqual(pc.merkle_root([a, b, c]), pc.sha256d(pc.sha256d(ha + hb) + pc.sha256d(hc + hc)))


class TestValidation(unittest.TestCase):
    def test_mine_and_add(self):
        ch, clock = mk_chain()
        b, st = mine_add(ch, "n1", clock)
        self.assertEqual(st, "added")
        self.assertEqual(ch.height(), 1)
        self.assertEqual(ch.tip_hash(), b.hash())
        self.assertEqual(ch.add_block(b), "duplicate")

    def test_dict_roundtrip_is_verifiable(self):
        ch, clock = mk_chain()
        b = pc.mine_block(ch, "n1", now_fn=lambda: clock[0])
        other, _ = mk_chain(clock)
        self.assertEqual(other.add_block(pc.Block.from_dict(b.to_dict())), "added")

    def test_tampered_nonce_rejected(self):
        ch, clock = mk_chain()
        b = pc.mine_block(ch, "n1", now_fn=lambda: clock[0])
        t = pc.bits_to_target(b.header.bits)
        n = b.header.nonce + 1
        while True:
            b.header.nonce = n
            if not pc.hash_meets_target(b.hash(), t):
                break
            n += 1
        self.assertEqual(ch.add_block(b), "invalid:pow")

    def test_tampered_tx_rejected(self):
        ch, clock = mk_chain()
        b = pc.mine_block(ch, "n1", ["pay:x:1"], now_fn=lambda: clock[0])
        b.txs[1] = "pay:x:1000000"
        self.assertEqual(ch.add_block(b), "invalid:merkle")

    def test_wrong_bits_rejected(self):
        ch, clock = mk_chain()
        b = pc.mine_block(ch, "n1", now_fn=lambda: clock[0])
        b.header.bits = 0x1F00FFFF
        self.assertEqual(ch.add_block(b), "invalid:bits")

    def test_future_timestamp_rejected(self):
        ch, clock = mk_chain()
        b = pc.mine_block(ch, "n1", now_fn=lambda: clock[0] + 100000)
        self.assertEqual(ch.add_block(b), "invalid:time_future")

    def test_coinbase_rules(self):
        ch, clock = mk_chain()
        b = pc.mine_block(ch, "n1", now_fn=lambda: clock[0])
        b.txs[0] = "coinbase:n1:7:0"                 # ارتفاع خاطئ
        b.header.merkle = pc.merkle_root(b.txs)
        self.assertEqual(ch.add_block(b), "invalid:coinbase")
        b2 = pc.mine_block(ch, "n1", ["coinbase:evil:1:0"], now_fn=lambda: clock[0])
        self.assertEqual(ch.add_block(b2), "invalid:extra_coinbase")

    def test_malformed_dict_rejected(self):
        node = pc.PowNode("x", pc.ChainParams(genesis_bits=EASY))
        self.assertTrue(node.receive_block({"version": 1}).startswith("invalid"))
        self.assertTrue(node.receive_block("nope").startswith("invalid"))

    def test_orphan_then_parent(self):
        src, clock = mk_chain()
        b1, _ = mine_add(src, "n1", clock)
        b2, _ = mine_add(src, "n1", clock)
        dst, _ = mk_chain(clock)
        self.assertEqual(dst.add_block(b2), "orphan")
        self.assertEqual(dst.add_block(b1), "added")
        self.assertEqual(dst.height(), 2)
        self.assertEqual(dst.tip_hash(), b2.hash())

    def test_pow_node_rebroadcasts_orphan_after_parent_connects(self):
        src, clock = mk_chain()
        b1, _ = mine_add(src, "n1", clock)
        b2, _ = mine_add(src, "n1", clock)
        relayed = []
        relay = pc.PowNode("relay", src.params,
                           broadcast=lambda data, sender: relayed.append(pc.Block.from_dict(data).hash()))
        self.assertEqual(relay.receive_block(b2.to_dict(), "peer"), "orphan")
        self.assertEqual(relayed, [])
        self.assertEqual(relay.receive_block(b1.to_dict(), "peer"), "added")
        self.assertEqual(relayed, [b1.hash(), b2.hash()])
        self.assertEqual(relay.chain.tip_hash(), b2.hash())
        self.assertEqual(relay.stats["accepted"], 2)


class TestForksAndRetarget(unittest.TestCase):
    def test_reorg_to_chain_with_more_work(self):
        clock = [pc.ChainParams().genesis_time + 1000]
        a, _ = mk_chain(clock)
        a1, _ = mine_add(a, "A", clock)
        b, _ = mk_chain(clock)
        b1, _ = mine_add(b, "B", clock)
        b2, _ = mine_add(b, "B", clock)
        x, _ = mk_chain(clock)
        self.assertEqual(x.add_block(a1), "added")
        self.assertEqual(x.add_block(b1), "side")        # عمل متساوٍ: يبقى الأول
        self.assertEqual(x.add_block(b2), "reorg")       # أكثر عملاً: ننتقل
        self.assertEqual(x.tip_hash(), b2.hash())
        self.assertEqual(x.height(), 2)

    def test_retarget_makes_fast_chain_harder(self):
        clock = [pc.ChainParams().genesis_time + 1]       # كتل متلاحقة بعد genesis مباشرة
        ch, _ = mk_chain(clock, retarget_interval=4, target_spacing=10)
        old = pc.bits_to_target(ch.tip().header.bits)
        for _ in range(4):
            _, st = mine_add(ch, "n", clock)             # كتلة/ثانية ← أسرع بكثير من 10ث
            self.assertEqual(st, "added")
        span = 4 * 10
        blocks = ch.main_chain()
        t0, t3 = blocks[0].header.time, blocks[3].header.time
        actual = max(span // 4, min(span * 4, t3 - t0))
        expect_bits = pc.target_to_bits(max(1, min(old * actual // span, pc.bits_to_target(EASY))))
        self.assertEqual(blocks[4].header.bits, expect_bits)
        self.assertLess(pc.bits_to_target(blocks[4].header.bits), old)       # أصعب (≈ ربع الهدف)


class TestNetwork(unittest.TestCase):
    def test_race_converges_and_replays(self):
        rep = pc.simulate_network(4, 5, pc.ChainParams(genesis_bits=0x2000FFFF, retarget_interval=1000))
        self.assertTrue(rep["converged"], rep)
        self.assertGreaterEqual(min(n["height"] for n in rep["nodes"]), 5)
        # إعادة تشغيل كاملة من الصفر على سلسلة جديدة: كل كتلة تُقبل (التحقق مستقل عن المُعدِّن)
        fresh = pc.Chain(pc.ChainParams(genesis_bits=0x2000FFFF, retarget_interval=1000))
        for d in rep["best_chain"][1:]:
            self.assertIn(fresh.add_block(pc.Block.from_dict(d)), ("added", "reorg"))
        self.assertEqual(fresh.height(), len(rep["best_chain"]) - 1)
        self.assertTrue(all(w.startswith("mesh_node_") for w in rep["winners_by_height"]))


if __name__ == "__main__":
    unittest.main()
