# -*- coding: utf-8 -*-
"""محفظة العقدة: سلسلة EVM محلية حقيقية (eth-tester) وعقد ERC-20 حقيقي (vyper) وBitcoin بتوقيع يُتحقق منه."""
import json
import os
import stat
from decimal import Decimal

import pytest

web3 = pytest.importorskip("web3")
pytest.importorskip("eth_tester")
pytest.importorskip("embit")
vyper = pytest.importorskip("vyper")

from web3 import EthereumTesterProvider, Web3

from ai import crypto_wallet as cw
from ai.crypto_wallet import BtcAdapter, EvmAdapter, Network, Wallet, WalletError

MNEMONIC = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about"
TESTER_CHAIN = 131277322940537
LOCAL = Network("local", "evm", "Local", "ETH", 18, True, chain_id=TESTER_CHAIN, explorer_tx="x/")
LOCALMAIN = Network("localmain", "evm", "LocalMain", "ETH", 18, False, chain_id=TESTER_CHAIN, explorer_tx="x/")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("NSM_WALLET_") or k.startswith("NSM_RPC_"):
            monkeypatch.delenv(k, raising=False)


@pytest.fixture
def chain(tmp_path):
    w3 = Web3(EthereumTesterProvider())
    nets = {"local": LOCAL, "localmain": LOCALMAIN}
    adapters = {"local": EvmAdapter(LOCAL, w3), "localmain": EvmAdapter(LOCALMAIN, w3)}
    wallet = Wallet(("mnemonic", MNEMONIC), state_dir=str(tmp_path / "state"), adapters=adapters, networks=nets)
    w3.eth.send_transaction({"from": w3.eth.accounts[0], "to": wallet.address("local"), "value": 5 * 10 ** 18})
    return w3, wallet


def _dest(w3):
    return w3.eth.accounts[3]


# ── مفاتيح وعناوين (متجهات مرجعية معروفة) ──
def test_known_address_vectors():
    w = Wallet(("mnemonic", MNEMONIC), state_dir="/tmp/nsm_w_vec")
    assert w.address("ethereum") == "0x9858EfFD232B4033E47d90003D41EC34EcaEda94"
    assert w.address("bitcoin") == "bc1qcr8te4kr609gcawutmrza0j4xv80jy8z306fyu"          # متجه BIP84
    assert w.address("bitcoin-testnet") == "tb1q6rz28mcfaxtmd6v789l9rrlrusdprr9pqcpvkl"
    assert "redacted" in repr(w) and MNEMONIC not in repr(w)


def test_secret_loading_rules(tmp_path, monkeypatch):
    f = tmp_path / "k"
    f.write_text(MNEMONIC + "\n")
    os.chmod(f, 0o644)
    monkeypatch.setenv("NSM_WALLET_KEY_FILE", str(f))
    with pytest.raises(WalletError, match="permissions"):
        cw.load_secret()
    os.chmod(f, 0o600)
    assert cw.load_secret() == ("mnemonic", MNEMONIC)
    f.write_text("abandon " * 11 + "abandon\n")
    with pytest.raises(WalletError, match="checksum"):
        cw.load_secret()
    f.write_text("11" * 32 + "\n")
    assert cw.load_secret()[0] == "evm_key"
    monkeypatch.delenv("NSM_WALLET_KEY_FILE")
    with pytest.raises(WalletError, match="no_wallet_secret"):
        cw.load_secret()


def test_cli_new_writes_600_file_without_printing_mnemonic(tmp_path, capsys, monkeypatch):
    out = tmp_path / "w" / "key"
    assert cw._cli(["new", "--out", str(out)]) == 0
    shown = capsys.readouterr().out
    words = out.read_text().split()
    assert len(words) == 24 and not any(w in shown.split() for w in words[:3] if len(w) > 4 and w not in ("note",))
    assert "tb1q" in shown and stat.S_IMODE(out.stat().st_mode) == 0o600
    assert cw._cli(["new", "--out", str(out)]) == 2                      # لا يكتب فوق ملف موجود


# ── EVM (سلسلة محلية حقيقية) ──
def test_dry_run_is_default_and_moves_nothing(chain):
    w3, w = chain
    before = w3.eth.get_balance(w.address("local"))
    r = w.transfer("local", _dest(w3), "1")
    assert r["dry_run"] and not r["broadcast"] and r["problems"] == [] and Decimal(r["fee"]) > 0
    assert w3.eth.get_balance(w.address("local")) == before


def test_native_transfer_end_to_end(chain):
    w3, w = chain
    dest, d0 = _dest(w3), w3.eth.get_balance(_dest(w3))
    r = w.transfer("local", dest, "1.25", dry_run=False, wait=10)
    assert r["broadcast"] and r["status"] == "confirmed" and r["txid"].startswith("0x")
    assert w3.eth.get_balance(dest) - d0 == 1_250_000_000_000_000_000
    assert w.state.spent_24h("local", "ETH") == Decimal("1.25")
    audit = (w.state.audit_path).read_text()
    assert r["txid"] in audit and MNEMONIC not in audit and "abandon" not in audit


def test_limits_and_balance_block_before_any_broadcast(chain, monkeypatch):
    w3, w = chain
    monkeypatch.setenv("NSM_WALLET_MAX_PER_TX_LOCAL", "0.5")
    r = w.transfer("local", _dest(w3), "1", dry_run=False)
    assert not r["broadcast"] and any("per_tx" in p for p in r["problems"])
    monkeypatch.setenv("NSM_WALLET_MAX_PER_TX_LOCAL", "100")
    monkeypatch.setenv("NSM_WALLET_DAILY_MAX_LOCAL", "2")
    assert w.transfer("local", _dest(w3), "1.5", dry_run=False)["broadcast"]
    r = w.transfer("local", _dest(w3), "1", dry_run=False)
    assert not r["broadcast"] and any("daily" in p for p in r["problems"])
    monkeypatch.setenv("NSM_WALLET_DAILY_MAX_LOCAL", "1000")
    r = w.transfer("local", _dest(w3), "50", dry_run=False)
    assert not r["broadcast"] and "insufficient_balance_for_amount_plus_fee" in r["problems"]
    monkeypatch.setenv("NSM_WALLET_MAX_FEE_LOCAL", "0.0000001")
    assert any("fee_above_cap" in p for p in w.transfer("local", _dest(w3), "0.1")["problems"])


def test_input_validation(chain):
    w3, w = chain
    for bad, msg in ((1.5, "string_or_decimal"), ("0", "positive"), ("-1", "positive"), ("abc", "invalid_amount"),
                     ("1e3", None), ("+1", None), (".5", None), ("١٢٣", None), ("0.0000000000000000001", "decimals")):
        with pytest.raises(WalletError):
            w.transfer("local", _dest(w3), bad)
    ck = Web3.to_checksum_address(_dest(w3))
    i = next(i for i, c in enumerate(ck) if i > 1 and c.isalpha())
    bad_ck = ck[:i] + ck[i].swapcase() + ck[i + 1:]                 # خلط أحرف يكسر checksum EIP-55
    assert bad_ck != ck and bad_ck.lower() == ck.lower() and bad_ck not in (ck.lower(), ck.upper())
    for addr, msg in (("0x123", "invalid_evm_address"), (cw.ZERO_ADDR, "zero_address"),
                      (bad_ck, "checksum"), ("hello", "invalid_evm_address")):
        with pytest.raises(WalletError, match=msg):
            w.transfer("local", addr, "0.1")
    with pytest.raises(WalletError, match="unknown_network"):
        w.transfer("nope", _dest(w3), "0.1")


def test_rpc_chain_id_mismatch_is_refused(tmp_path):
    w3 = Web3(EthereumTesterProvider())
    wrong = Network("wrongnet", "evm", "Wrong", "ETH", 18, True, chain_id=1)
    w = Wallet(("mnemonic", MNEMONIC), state_dir=str(tmp_path), adapters={"wrongnet": EvmAdapter(wrong, w3)},
               networks={"wrongnet": wrong})
    with pytest.raises(WalletError, match="rpc_chain_id_mismatch"):
        w.balance("wrongnet")


def test_mainnet_is_gated_by_flag_allowlist_and_exact_phrase(chain, monkeypatch):
    w3, w = chain
    dest = _dest(w3)
    w3.eth.send_transaction({"from": w3.eth.accounts[0], "to": w.address("localmain"), "value": 1})  # نفس العنوان
    r = w.transfer("localmain", dest, "0.001")
    assert any("mainnet_disabled" in p for p in r["problems"]) and any("allowlist" in p for p in r["problems"])
    phrase = r["confirm_phrase"]
    assert phrase == f"CONFIRM localmain 0.001 ETH TO {dest.lower()}"
    monkeypatch.setenv("NSM_WALLET_ALLOW_MAINNET", "1")
    monkeypatch.setenv("NSM_WALLET_ALLOWLIST", dest)
    r = w.transfer("localmain", dest, "0.001", dry_run=False, confirm="yes")
    assert not r["broadcast"] and r["problems"] == ["confirmation_phrase_mismatch"]
    r = w.transfer("localmain", dest, "0.001", dry_run=False, confirm=phrase)
    assert r["broadcast"] and r["mainnet"]
    r = w.transfer("localmain", dest, "0.002", dry_run=False, confirm=phrase)       # عبارة لمبلغ آخر
    assert not r["broadcast"] and r["problems"] == ["confirmation_phrase_mismatch"]


# ── ERC-20 حقيقي (عقد vyper منشور على السلسلة المحلية) ──
ERC20_SRC = '''
# pragma version ^0.4.0
name: public(String[32])
symbol: public(String[8])
decimals: public(uint8)
balanceOf: public(HashMap[address, uint256])
event Transfer:
    sender: indexed(address)
    receiver: indexed(address)
    value: uint256
@deploy
def __init__(_name: String[32], _symbol: String[8], _decimals: uint8, _supply: uint256):
    self.name = _name
    self.symbol = _symbol
    self.decimals = _decimals
    self.balanceOf[msg.sender] = _supply
    log Transfer(sender=empty(address), receiver=msg.sender, value=_supply)
@external
def transfer(_to: address, _value: uint256) -> bool:
    self.balanceOf[msg.sender] -= _value
    self.balanceOf[_to] += _value
    log Transfer(sender=msg.sender, receiver=_to, value=_value)
    return True
'''


@pytest.fixture
def token(chain):
    w3, w = chain
    out = vyper.compile_code(ERC20_SRC, output_formats=["abi", "bytecode"])
    c = w3.eth.contract(abi=out["abi"], bytecode=out["bytecode"])
    rc = w3.eth.wait_for_transaction_receipt(
        c.constructor("Test USD", "tUSD", 6, 1_000_000 * 10 ** 6).transact({"from": w3.eth.accounts[0]}))
    inst = w3.eth.contract(address=rc.contractAddress, abi=out["abi"])
    inst.functions.transfer(w.address("local"), 500 * 10 ** 6).transact({"from": w3.eth.accounts[0]})
    return inst


def test_erc20_balance_and_transfer(chain, token):
    w3, w = chain
    b = w.balance("local", token.address)
    assert b["symbol"] == "tUSD" and b["balance"] == "500" and b["decimals"] == 6
    dest = _dest(w3)
    plan = w.transfer("local", dest, "12.5", token=token.address)
    assert plan["symbol"] == "tUSD" and plan["problems"] == [] and not plan["broadcast"]
    r = w.transfer("local", dest, "12.5", token=token.address, dry_run=False, wait=10)
    assert r["broadcast"] and r["status"] == "confirmed"
    assert token.functions.balanceOf(dest).call() == 12_500_000
    assert token.functions.balanceOf(w.address("local")).call() == 487_500_000
    assert w.state.spent_24h("local", "tUSD") == Decimal("12.5")


def test_erc20_guards(chain, token):
    w3, w = chain
    with pytest.raises(WalletError, match="insufficient_token_balance"):
        w.transfer("local", _dest(w3), "501", token=token.address)
    with pytest.raises(WalletError, match="decimals"):
        w.transfer("local", _dest(w3), "0.0000001", token=token.address)           # التوكن 6 خانات
    with pytest.raises(WalletError, match="not_an_erc20_contract"):
        w.transfer("local", _dest(w3), "1", token=w3.eth.accounts[5])               # عنوان حساب لا عقد
    with pytest.raises(WalletError, match="invalid_evm_address"):
        w.transfer("local", _dest(w3), "1", token="0xnope")


# ── Bitcoin: بناء وتوقيع ويُتحقق من التوقيع بعد تحليل المعاملة ──
class FakeBtcApi:
    def __init__(self, utxos, rate=5):
        self.utxos, self.rate, self.posted = utxos, rate, []

    def __call__(self, url, data=None, timeout=20):
        if url.endswith("/utxo"):
            return json.dumps(self.utxos).encode()
        if url.endswith("/fees/recommended"):
            return json.dumps({"halfHourFee": self.rate}).encode()
        if url.endswith("/tx") and data is not None:
            self.posted.append(data.decode())
            from embit.transaction import Transaction
            return Transaction.parse(bytes.fromhex(data.decode())).txid().hex().encode()
        raise AssertionError(url)


def _btc_wallet(tmp_path, utxos, rate=5, net_id="bitcoin-testnet"):
    api = FakeBtcApi(utxos, rate)
    net = cw.NETWORKS[net_id]
    return Wallet(("mnemonic", MNEMONIC), state_dir=str(tmp_path), adapters={net_id: BtcAdapter(net, api)}), api


def _utxo(value, i=0, confirmed=True):
    return {"txid": f"{i + 1:02x}" * 32, "vout": i, "value": value, "status": {"confirmed": confirmed}}


def test_btc_transfer_signs_validly_and_accounts_for_every_satoshi(tmp_path):
    from embit import ec, script
    from embit.transaction import Transaction
    w, api = _btc_wallet(tmp_path, [_utxo(60_000), _utxo(1_000_000, 1, confirmed=False), _utxo(40_000, 2)])
    me = w.address("bitcoin-testnet")
    dest = "tb1qw508d6qejxtdg4y5r3zarvary0c5xw7kxpjzsx"   # عنوان testnet صالح بصيغة bech32
    dry = w.transfer("bitcoin-testnet", dest, "0.0007")
    assert dry["problems"] == [] and not api.posted
    r = w.transfer("bitcoin-testnet", dest, "0.0007", dry_run=False)
    assert r["broadcast"] and len(api.posted) == 1
    tx = Transaction.parse(bytes.fromhex(api.posted[0]))
    assert r["txid"] == tx.txid().hex()
    assert len(tx.vin) == 2                                 # 60k وحدها لا تكفي 70k+رسوم؛ غير المؤكد لم يُستخدم
    paid = {out.script_pubkey.data: out.value for out in tx.vout}
    assert paid[script.address_to_scriptpubkey(dest).data] == 70_000
    fee_sats = 100_000 - sum(o.value for o in tx.vout)
    assert Decimal(r["fee"]) * 10 ** 8 == fee_sats and fee_sats > 0
    assert paid[script.address_to_scriptpubkey(me).data] == 100_000 - 70_000 - fee_sats    # الباقي لنا
    k = w.adapter("bitcoin-testnet")._key(("mnemonic", MNEMONIC))
    pub = k.key.get_public_key()
    code = script.p2pkh_from_p2wpkh(script.p2wpkh(pub))
    for i, vin in enumerate(tx.vin):
        sig, pk = vin.witness.items
        assert pk == pub.sec() and sig[-1] == 1
        assert pub.verify(ec.Signature.parse(sig[:-1]), tx.sighash_segwit(i, code, [60_000, 40_000][i]))


def test_btc_guards(tmp_path, monkeypatch):
    w, api = _btc_wallet(tmp_path, [_utxo(10_000)])
    dest = "tb1qw508d6qejxtdg4y5r3zarvary0c5xw7kxpjzsx"
    r = w.transfer("bitcoin-testnet", dest, "0.001")
    assert "insufficient_balance_for_amount_plus_fee" in r["problems"]
    with pytest.raises(WalletError, match="dust"):
        w.transfer("bitcoin-testnet", dest, "0.000001")
    with pytest.raises(WalletError, match="wrong_network"):
        w.transfer("bitcoin-testnet", "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4", "0.0001")
    with pytest.raises(WalletError, match="invalid_btc_address"):
        w.transfer("bitcoin-testnet", "tb1qnotvalid", "0.0001")
    with pytest.raises(WalletError, match="no_tokens"):
        w.balance("bitcoin-testnet", token="0x1")
    w2, _ = _btc_wallet(tmp_path / "b", [_utxo(100_000)], rate=40_000)             # رسوم مبالغ فيها
    monkeypatch.setenv("NSM_WALLET_MAX_FEE_BITCOIN_TESTNET", "0.001")
    assert any("fee_above_cap" in p for p in w2.transfer("bitcoin-testnet", dest, "0.0001")["problems"])


def test_btc_dust_change_goes_to_fee_not_an_unspendable_output(tmp_path):
    from embit.transaction import Transaction
    w, api = _btc_wallet(tmp_path, [_utxo(10_900)], rate=1)
    dest = "tb1qw508d6qejxtdg4y5r3zarvary0c5xw7kxpjzsx"
    r = w.transfer("bitcoin-testnet", dest, "0.000106", dry_run=False)
    tx = Transaction.parse(bytes.fromhex(api.posted[0]))
    assert len(tx.vout) == 1 and r["broadcast"]


def test_btc_mainnet_needs_the_same_gates(tmp_path):
    w, api = _btc_wallet(tmp_path, [_utxo(500_000)], net_id="bitcoin")
    dest = "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4"
    r = w.transfer("bitcoin", dest, "0.0001", dry_run=False)
    assert not r["broadcast"] and not api.posted
    assert any("mainnet_disabled" in p for p in r["problems"]) and r["confirm_phrase"].startswith("CONFIRM bitcoin ")


def test_all_networks_defined_sanely():
    assert len([n for n in cw.NETWORKS.values() if n.testnet]) >= 5
    for n in cw.NETWORKS.values():
        assert (n.kind == "evm" and n.chain_id > 0 and n.rpc.startswith("https://")) or \
               (n.kind == "btc" and n.btc_net in ("main", "test") and n.api.startswith("https://"))
    ids = [n.chain_id for n in cw.NETWORKS.values() if n.kind == "evm"]
    assert len(ids) == len(set(ids))
