# -*- coding: utf-8 -*-
"""واجهة /v2/wallet على العقدة: معطّلة افتراضياً، توكن، محلية للتحويل، dry-run افتراضي، ومسار حقيقي على سلسلة محلية."""
import asyncio

import pytest

pytest.importorskip("web3")
pytest.importorskip("eth_tester")
pytest.importorskip("embit")

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from web3 import EthereumTesterProvider, Web3

from ai import crypto_wallet as cw
from ai import wallet_api as wa

MNEMONIC = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about"
LOCAL = cw.Network("local", "evm", "Local", "ETH", 18, True, chain_id=131277322940537, explorer_tx="x/")
TOKEN = "ctl-token-for-tests"
H = {"X-NSM-Control-Token": TOKEN}


@pytest.fixture
def env(monkeypatch, tmp_path):
    for k in ("NSM_WALLET_ALLOW_MAINNET", "NSM_WALLET_ALLOWLIST"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NSM_WALLET_ENABLED", "1")
    monkeypatch.setenv("NSM_CONTROL_TOKEN", TOKEN)
    w3 = Web3(EthereumTesterProvider())
    wallet = cw.Wallet(("mnemonic", MNEMONIC), state_dir=str(tmp_path), networks={"local": LOCAL},
                       adapters={"local": cw.EvmAdapter(LOCAL, w3)})
    w3.eth.send_transaction({"from": w3.eth.accounts[0], "to": wallet.address("local"), "value": 3 * 10 ** 18})
    monkeypatch.setattr(wa, "_wallet", wallet)
    return w3, wallet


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


def test_disabled_by_default(env, monkeypatch):
    monkeypatch.delenv("NSM_WALLET_ENABLED")
    assert _run(lambda c: _post(c, "networks")) == (403, {"ok": False, "error": "wallet_disabled"})


def test_token_required_even_when_enabled(env, monkeypatch):
    async def sc(c):
        return [(await _post(c, "networks", headers=h))[0] for h in ({}, {"X-NSM-Control-Token": "x"})]
    assert _run(sc) == [401, 401]
    monkeypatch.delenv("NSM_CONTROL_TOKEN")                       # بلا توكن مضبوط على العقدة: لا يُفتح أبداً
    assert _run(lambda c: _post(c, "networks", headers={"X-NSM-Control-Token": ""}))[0] == 401


def test_networks_address_balance(env):
    w3, wallet = env

    async def sc(c):
        return [await _post(c, "networks"), await _post(c, "address", {"network": "local"}),
                await _post(c, "balance", {"network": "local"}), await _post(c, "address", {"network": "nope"}),
                await _post(c, "bogus")]
    nets, addr, bal, bad, unknown = _run(sc)
    assert any(n["id"] == "ethereum" for n in nets[1]["result"])
    assert addr[1]["result"]["address"] == wallet.address("local")
    assert bal[1]["result"]["balance"] == "3"
    assert bad[0] == 400 and "unknown_network" in bad[1]["error"] and unknown[0] == 404
    assert MNEMONIC not in str([nets, addr, bal])                  # لا أسرار في أي استجابة


def test_transfer_is_dry_run_unless_broadcast_is_explicit_true(env):
    w3, wallet = env
    dest = w3.eth.accounts[4]
    before = w3.eth.get_balance(dest)

    async def sc(c):
        base = {"network": "local", "to": dest, "amount": "1"}
        return [await _post(c, "transfer", base),
                await _post(c, "transfer", {**base, "broadcast": "true"}),     # نص لا boolean
                await _post(c, "transfer", {**base, "broadcast": 1}),
                await _post(c, "transfer", {**base, "amount": 1}),             # رقم JSON مرفوض
                await _post(c, "transfer", {**base, "broadcast": True})]
    r = _run(sc)
    assert [x[0] for x in r] == [200, 200, 200, 400, 200]
    assert all(x[1]["result"]["broadcast"] is False for x in r[:3])
    assert r[4][1]["result"]["broadcast"] is True
    assert w3.eth.get_balance(dest) - before == 10 ** 18          # أُرسل مرة واحدة فقط


def test_transfer_refused_behind_any_proxy_header(env):
    w3, wallet = env
    body = {"network": "local", "to": w3.eth.accounts[4], "amount": "1", "broadcast": True}
    before = w3.eth.get_balance(w3.eth.accounts[4])

    async def sc(c):
        out = []
        for hdr in ("CF-Connecting-IP", "X-Forwarded-For", "CF-Ray", "Forwarded", "X-Real-IP"):
            out.append((await _post(c, "transfer", body, headers={**H, hdr: "1.2.3.4"}))[1]["error"])
        out.append((await _post(c, "balance", {"network": "local"}, headers={**H, "CF-Connecting-IP": "1.2.3.4"}))[0])
        return out
    r = _run(sc)
    assert r[:5] == ["wallet_transfer_local_only"] * 5 and r[5] == 200     # القراءة مسموحة، التحويل لا
    assert w3.eth.get_balance(w3.eth.accounts[4]) == before


def test_transfer_refused_for_non_loopback_client(env, monkeypatch):
    w3, _ = env
    monkeypatch.setattr(wa, "LOOPBACK", {"10.9.9.9"})
    body = {"network": "local", "to": w3.eth.accounts[4], "amount": "1", "broadcast": True}
    assert _run(lambda c: _post(c, "transfer", body)) == (403, {"ok": False, "error": "wallet_transfer_local_only"})


def test_invalid_inputs_and_no_internal_leak(env, monkeypatch):
    w3, wallet = env

    async def sc(c):
        r = await c.post("/v2/wallet/transfer", data="{bad", headers=H)
        return [r.status, await _post(c, "transfer", {"network": "local", "to": 5, "amount": "1"}),
                await _post(c, "transfer", {"network": "local", "to": "0x123", "amount": "1"})]
    s, a, b = _run(sc)
    assert s == 400 and a[0] == 400 and b[0] == 400 and "invalid_evm_address" in b[1]["error"]

    def boom(*_a, **_k):
        raise RuntimeError("secret /home/user/.nsm_wallet/key")
    monkeypatch.setattr(wallet, "balance", boom)
    st, body = _run(lambda c: _post(c, "balance", {"network": "local"}))
    assert st == 500 and "RuntimeError" in body["error"] and ".nsm_wallet" not in str(body)


def test_node_launcher_registers_route_and_starts_without_wallet_deps():
    import subprocess
    import sys
    import ai.node_launcher as nl
    assert 'web.post("/v2/wallet/{action}", handle_wallet)' in open(nl.__file__, encoding="utf-8").read()
    code = ("import sys, ai.node_launcher, ai.wallet_api, ai.crypto_wallet;"
            "bad=[m for m in ('web3','eth_account','embit') if m in sys.modules];"
            "sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=str(__import__("pathlib").Path(nl.__file__).resolve().parent.parent))
    assert r.returncode == 0, r.stderr[-300:]       # استيراد العقدة لا يجرّ web3/embit (تبعيات اختيارية)
