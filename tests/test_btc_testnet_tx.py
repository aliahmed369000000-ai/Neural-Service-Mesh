# -*- coding: utf-8 -*-
"""أداة بثّ testnet: توقيع صحيح، لا إرسال لأي واجهة خارجية، ورفض غير testnet (بلا إنترنت)."""
import json
import unittest

import pytest

pytest.importorskip("embit")

from ai.btc_p2p import parse_tx                      # noqa: E402
from scripts import btc_testnet_tx as tool           # noqa: E402

COINS = [{"txid": "11" * 32, "vout": 0, "value": 50_000, "status": {"confirmed": True}},
         {"txid": "22" * 32, "vout": 1, "value": 700, "status": {"confirmed": True}}]


def _http(rows):
    def get(url, data=None):
        assert data is None and url.startswith(tool.API) and url.endswith("/utxo")
        return json.dumps(rows).encode()
    return get


@pytest.fixture
def seed(tmp_path):
    return str(tmp_path / "seed.txt")


def test_no_funds_returns_testnet_address_and_keeps_seed(seed):
    address, raw = tool.make_tx(seed, _http([]))
    assert address.startswith("tb1") and raw is None
    assert tool.make_tx(seed, _http([]))[0] == address


def test_signed_tx_is_valid_and_signature_verifies(seed):
    from embit import ec, script
    from embit.transaction import Transaction
    address, raw = tool.make_tx(seed, _http(COINS))
    tx = parse_tx(bytes.fromhex(raw))
    assert tx.has_witness
    etx = Transaction.from_string(raw)
    values = {c["txid"]: c["value"] for c in COINS}
    for i, vin in enumerate(etx.vin):
        sig, pub = vin.witness.items
        key = ec.PublicKey.parse(pub)
        assert script.p2wpkh(key).address(tool.cw.BtcAdapter(
            tool.cw.NETWORKS["bitcoin-testnet"])._embit_net()) == address
        digest = etx.sighash_segwit(i, script.p2pkh(key), values[vin.txid.hex()])
        assert key.verify(ec.Signature.parse(sig[:-1]), digest)
    assert 0 < sum(values.values()) - tx.total_out() < 1_000


def test_run_refuses_mainnet(seed):
    calls = []

    def local(url, token="", body=None):
        calls.append(body)
        return {"network": "mainnet"}

    assert tool.run("x", "t", seed, local=local) is False and calls == [None]


def test_run_broadcasts_and_reports_served(seed):
    sent = {}

    def local(url, token="", body=None):
        if body:
            sent["txid"] = parse_tx(bytes.fromhex(body["hex"])).txid_hex
            return {"ok": True, "announced_to": 1}
        return {"network": "testnet", "served_tx": {sent.get("txid"): 1}}

    assert tool.run("x", "t", seed, http=_http(COINS), local=local) is True
