# -*- coding: utf-8 -*-
"""عنوان استلام البيتكوين للعقدة: افتراضي صالح، تجاوز بالبيئة يفشل مغلقاً، قراءة فقط بلا مفتاح،
ولا يفتح أي حاجز إرسال ولا يدخل قائمة السماح."""
import asyncio
import json

import pytest

pytest.importorskip("embit")

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from embit import script

from ai import crypto_wallet as cw
from ai import wallet_api as wa

ADDR = "bc1q07a4jkdkx3k0af2z58htv3tml6cvh4c5cjtc8x"
MNEMONIC = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about"
TOKEN = "ctl-token-for-tests"
H = {"X-NSM-Control-Token": TOKEN}
UTXO = {"txid": "aa" * 32, "vout": 0, "value": 50_000, "status": {"confirmed": True}}
UNCONF = {"txid": "bb" * 32, "vout": 1, "value": 999, "status": {"confirmed": False}}


class FakeHttp:
    def __init__(self, utxos=(UTXO, UNCONF)):
        self.utxos, self.urls = list(utxos), []

    def __call__(self, url, data=None, timeout=20):
        self.urls.append(url)
        if "fees/recommended" in url:
            return json.dumps({"halfHourFee": 5}).encode()
        return json.dumps(self.utxos).encode()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ("NSM_WALLET_KEY_FILE", "NSM_WALLET_MNEMONIC", "NSM_RECEIVE_ADDRESS_BITCOIN",
              "NSM_RECEIVE_ADDRESS_BITCOIN_TESTNET", "NSM_WALLET_ALLOW_MAINNET", "NSM_WALLET_ALLOWLIST"):
        monkeypatch.delenv(k, raising=False)


def _wallet(tmp_path, secret=None, http=None):
    http = http or FakeHttp()
    return cw.Wallet(secret, state_dir=str(tmp_path),
                     adapters={"bitcoin": cw.BtcAdapter(cw.NETWORKS["bitcoin"], http)}), http


def _derived(net_id):
    return cw.BtcAdapter(cw.NETWORKS[net_id]).derive(("mnemonic", MNEMONIC))[0]


def test_default_is_a_valid_mainnet_p2wpkh_address():
    assert cw.DEFAULT_RECEIVE_ADDRESSES["bitcoin"] == ADDR
    spk = script.address_to_scriptpubkey(ADDR)           # يفحص checksum bech32
    assert bytes(spk.data)[:2] == b"\x00\x14" and len(spk.data) == 22


def test_receive_works_with_no_secret_at_all(tmp_path):
    w, _ = _wallet(tmp_path)
    assert w.receive_address("bitcoin") == {"network": "bitcoin", "address": ADDR, "source": "default",
                                            "spendable_by_wallet": None}


def test_env_override_wins_and_is_validated(tmp_path, monkeypatch):
    other = _derived("bitcoin")
    assert other != ADDR
    monkeypatch.setenv("NSM_RECEIVE_ADDRESS_BITCOIN", other)
    w, _ = _wallet(tmp_path)
    got = w.receive_address("bitcoin")
    assert got["address"] == other and got["source"] == "env"


@pytest.mark.parametrize("bad", [
    ADDR[:-1] + ("q" if ADDR[-1] != "q" else "p"),        # checksum تالف
    "bc1qinvalid",                                        # ليس عنواناً
])
def test_invalid_override_fails_closed_not_default(tmp_path, monkeypatch, bad):
    monkeypatch.setenv("NSM_RECEIVE_ADDRESS_BITCOIN", bad)
    w, _ = _wallet(tmp_path)
    with pytest.raises(cw.WalletError, match="invalid_receive_address"):
        w.receive_address("bitcoin")


def test_testnet_address_rejected_on_mainnet(tmp_path, monkeypatch):
    monkeypatch.setenv("NSM_RECEIVE_ADDRESS_BITCOIN", _derived("bitcoin-testnet"))
    w, _ = _wallet(tmp_path)
    with pytest.raises(cw.WalletError, match="invalid_receive_address"):
        w.receive_address("bitcoin")


def test_spendable_flag_distinguishes_receive_only_from_own_address(tmp_path, monkeypatch):
    w, _ = _wallet(tmp_path, secret=("mnemonic", MNEMONIC))
    assert w.receive_address("bitcoin")["spendable_by_wallet"] is False      # الافتراضي ليس من هذه العبارة
    monkeypatch.setenv("NSM_RECEIVE_ADDRESS_BITCOIN", _derived("bitcoin"))
    assert w.receive_address("bitcoin")["spendable_by_wallet"] is True


def test_network_without_default_falls_back_to_derived_and_needs_secret(tmp_path):
    w = cw.Wallet(("mnemonic", MNEMONIC), state_dir=str(tmp_path))
    got = w.receive_address("bitcoin-testnet")
    assert got["source"] == "derived" and got["address"] == w.address("bitcoin-testnet")
    with pytest.raises(cw.WalletError, match="no_wallet_secret"):
        cw.Wallet(None, state_dir=str(tmp_path)).receive_address("bitcoin-testnet")


def test_receive_balance_is_watch_only_confirmed_only_and_queries_receive_address(tmp_path):
    w, http = _wallet(tmp_path)                     # بلا سر: لا يمكن اشتقاق أي عنوان
    out = w.receive_balance("bitcoin")
    assert out["address"] == ADDR and out["balance"] == "0.0005" and out["symbol"] == "BTC"
    assert "raw" not in out
    assert http.urls == [f"{cw.NETWORKS['bitcoin'].api}/address/{ADDR}/utxo"]


def test_receive_address_does_not_open_send_gates(tmp_path):
    w, http = _wallet(tmp_path, secret=("mnemonic", MNEMONIC))
    res = w.transfer("bitcoin", ADDR, "0.0001", dry_run=False)               # بث فعلي مطلوب لكنه مغلق
    assert res["broadcast"] is False
    assert any(p.startswith("mainnet_disabled") for p in res["problems"])
    assert any(p.startswith("destination_not_in_allowlist") for p in res["problems"])
    assert not any(u.endswith("/tx") for u in http.urls)                    # لم يُبثّ شيء


# ---------- الواجهة ----------

@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setenv("NSM_WALLET_ENABLED", "1")
    monkeypatch.setenv("NSM_CONTROL_TOKEN", TOKEN)
    w, http = _wallet(tmp_path)
    monkeypatch.setattr(wa, "_wallet", w)
    return w, http


def _run(scenario):
    async def go():
        app = web.Application()
        app.add_routes([web.post("/v2/wallet/{action}", wa.handle_wallet)])
        async with TestClient(TestServer(app)) as c:
            return await scenario(c)
    return asyncio.run(go())


async def _post(c, action, body=None, headers=H):
    r = await c.post(f"/v2/wallet/{action}", json=body or {}, headers=headers)
    return r.status, await r.json()


def test_api_receive_and_receive_balance(api):
    async def sc(c):
        return [await _post(c, "receive", {"network": "bitcoin"}),
                await _post(c, "receive_balance", {"network": "bitcoin"})]
    (s1, r1), (s2, r2) = _run(sc)
    assert s1 == 200 and r1["result"]["address"] == ADDR and r1["result"]["source"] == "default"
    assert s2 == 200 and r2["result"]["balance"] == "0.0005"


def test_api_receive_requires_token_and_enabled(api, monkeypatch):
    async def sc(c):
        return [(await _post(c, a, {"network": "bitcoin"}, headers=h))[0]
                for a in ("receive", "receive_balance") for h in ({}, {"X-NSM-Control-Token": "wrong"})]
    assert _run(sc) == [401, 401, 401, 401]
    monkeypatch.delenv("NSM_WALLET_ENABLED")
    assert _run(lambda c: _post(c, "receive", {"network": "bitcoin"}))[0] == 403


def test_api_invalid_override_is_a_400_not_a_silent_default(api, monkeypatch):
    monkeypatch.setenv("NSM_RECEIVE_ADDRESS_BITCOIN", "bc1qnope")
    status, body = _run(lambda c: _post(c, "receive", {"network": "bitcoin"}))
    assert status == 400 and body["error"].startswith("invalid_receive_address")
