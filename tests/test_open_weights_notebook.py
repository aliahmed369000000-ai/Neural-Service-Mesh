# -*- coding: utf-8 -*-
"""بنية دفتر Colab للعقد اللامركزية: يبقى قابلاً للتنفيذ وآمناً مع تطوّر المشروع."""
import json
import re
from pathlib import Path

NB = Path(__file__).resolve().parent.parent / "notebooks" / "NSM_Colab_Open_Weights_Nodes.ipynb"


def _cells():
    return json.loads(NB.read_text(encoding="utf-8"))["cells"]


def _code():
    return ["".join(c["source"]) for c in _cells() if c["cell_type"] == "code"]


def test_every_code_cell_compiles():
    for i, src in enumerate(_code()):
        compile(src, f"cell{i}", "exec")


def test_no_secrets_embedded():
    text = NB.read_text(encoding="utf-8")
    assert not re.search(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_|hf_[A-Za-z0-9]{20,}", text)


def test_gateway_is_module_and_never_tunneled():
    gw = next(s for s in _code() if "ai.open_weights_gateway" in s)
    assert "--tunnel" not in gw and "127.0.0.1" in gw       # البوابة محلية دائماً
    assert "NSM_CONTROL_TOKEN" in gw and "CONTROL_TOKEN = secrets.token_urlsafe" in gw


def test_mesh_is_real_join_with_safe_fallback():
    launch = next(s for s in _code() if "def launch_mesh" in s)
    assert "--seed-host" in launch and "--seed-port" in launch      # انضمام فعلي إلى SEED
    assert "--tunnel" in launch and "launch_mesh(False)" in launch  # تراجع محلي صريح
    assert "NUM_NODES = 4" in launch                                # 3 مصوّتين لمكافأة السمعة


def test_mesh_reasoning_uses_control_task_with_token_and_not_dry_run():
    src = next(s for s in _code() if "reasoning_benchmark" in s)
    assert "X-NSM-Control-Token" in src and '"dry_run": False' in src
    assert "merge_reasoning_results" in src


def test_gateway_exposure_is_opt_in_token_guarded_and_verified():
    src = next(s for s in _code() if "EXPOSE_GATEWAY" in s and "trycloudflare" in s)
    assert "SHOW_TOKEN = False" in src                         # التوكن لا يُطبع افتراضياً
    assert "len(GATEWAY_TOKEN) < 24" in src                    # يرفض التوكن الضعيف
    assert "no_auth.status_code == 401" in src                 # يتحقق عبر الرابط العام
    assert src.count("_stop_gateway_tunnel()") >= 4            # يُغلق عند أي فشل أمني
    assert 'f"http://127.0.0.1:{GATEWAY_PORT}"' in src         # النفق يشير للبوابة المحلية فقط


def test_exposure_cell_runs_after_gateway_and_cloudflared_install():
    order = [i for i, s in enumerate(_code()) if any(k in s for k in
             ("ai.open_weights_gateway", "urlretrieve", "EXPOSE_GATEWAY"))]
    names = ["ai.open_weights_gateway", "urlretrieve", "EXPOSE_GATEWAY"]
    pos = [next(i for i, s in enumerate(_code()) if n in s) for n in names]
    assert pos == sorted(pos)


def test_gateway_no_token_is_default_and_explicit_in_launch():
    gw = next(s for s in _code() if "ai.open_weights_gateway" in s)
    assert "GATEWAY_REQUIRE_TOKEN = False" in gw
    assert '*([] if GATEWAY_TOKEN else ["--no-auth"])' in gw      # العلم يُمرَّر صراحةً فقط عند غياب التوكن
    assert 'NODE_ENV.pop("NSM_LOCAL_LLM_KEY", None)' in gw         # لا مفتاح قديم يتسرب


def test_anonymous_exposure_verifies_without_spending_gpu():
    src = next(s for s in _code() if "EXPOSE_GATEWAY" in s and "trycloudflare" in s)
    anon = src.split("else:   # بلا توكن")[1].split("except requests")[0]
    assert "/v1/models" in anon and "chat/completions" not in anon   # لا توليد أثناء التحقق
    assert "بلا حد طلبات" in src                                       # تحذير صريح للمالك


def test_model_is_chosen_by_gpu_with_automatic_fallback():
    gw = next(s for s in _code() if "def start_gateway" in s)
    assert "choose_model" in gw and "detect_gpu_gb" in gw
    assert 'os.environ.get("NSM_LOCAL_MODEL", "").strip()' in gw       # فرض نموذج يدوياً يعطّل الاختيار والتراجع
    assert "for MODEL_ID in MODEL_CHAIN" in gw and "assert ready" in gw  # يجرّب الأصغر ثم يفشل بوضوح
    assert "gateway_proc.terminate()" in gw.split("def start_gateway")[1].split("ready, h = False")[0]  # لا بوابة يتيمة


def test_thinking_is_explicit_and_budgeted_in_gateway_launch():
    gw = next(s for s in _code() if "def start_gateway" in s)
    assert "THINKING = False" in gw and "THINKING_BUDGET = " in gw   # قِيس: التفكير أنفق الميزانية دون جواب على T4
    assert '"--thinking", "on" if THINKING else "off"' in gw and '"--thinking-budget"' in gw
    assert "reasoning_content" in gw and 'finish_reason' in gw           # يتحقق أن التفكير يُفصل ويُبلَّغ عن انقطاعه


def test_reasoning_timeout_stays_within_control_task_limit():
    src = next(s for s in _code() if "reasoning_benchmark" in s)
    limit = int(re.search(r"not 1 <= timeout_s <= (\d+)\b",
                          (NB.parent.parent / "ai" / "node_launcher.py").read_text(encoding="utf-8")
                          .split('if kind == "reasoning_benchmark":')[1]).group(1))
    assert int(re.search(r'"timeout_s": (\d+)', src).group(1)) <= limit   # وإلا رفضت العقدة المهمة (HTTP 400)


def test_transformers_upgrade_requested_for_new_architectures():
    inst = next(s for s in _code() if "pip" in s and "transformers" in s)
    assert '"-U", "transformers"' in inst        # أحدث إصدار: معماريات Qwen3.5/3.8 أحدث من 4.37


def test_model_chain_validates_generation_and_installs_quant_deps():
    pip = next(s for s in _code() if "pip" in s and "install" in s)
    assert "bitsandbytes" in pip and '"transformers",' in pip       # تكميم 4-bit + أحدث transformers
    gw = next(s for s in _code() if "def start_gateway" in s)
    assert "def smoke_test" in gw and "len(set(text)) < 4" in gw      # يرفض التوليد الفارغ/المكرر
    assert gw.count("أجرّب التالي في السلسلة") == 2                   # تراجع عند فشل التحميل وعند فساد التوليد
    assert "2400 if '27B' in model_id" in gw                          # مهلة تحميل أطول للنموذج الكبير
    assert 'NODE_ENV["NSM_LOCAL_MODEL"] = MODEL_ID' in gw             # العقد تعرف النموذج المعتمد فعلاً


def test_nodes_run_under_watchdog_and_stop_waits_for_exit():
    launch = next(s for s in _code() if "def launch_mesh" in s)
    assert "USE_WATCHDOG = True" in launch and "scripts/node_watchdog.py" in launch
    assert '"--", *tun]' in launch                                   # --tunnel يمرَّر للمشغّل بعد --
    assert "p.wait(timeout=45)" in launch and "p.kill()" in launch   # لا عقد يتيمة عند إعادة تشغيل الخلية
    assert "ai.node_launcher" in launch                              # مسار بلا حارس يبقى متاحاً (USE_WATCHDOG=False)


def test_receive_address_cell_is_read_only_and_off_by_default():
    src = next(s for s in _code() if "SHOW_RECEIVE_ADDRESS" in s)
    assert "SHOW_RECEIVE_ADDRESS = False" in src
    assert '"receive", "bitcoin"' in src and "NSM_WALLET_MNEMONIC" not in src and "send" not in src.lower().replace("receive", "")
    assert not __import__("re").search(r"mnemonic|key_file|--broadcast", src, __import__("re").I)


def test_smoke_test_requires_final_answer_and_speed_floor():
    gw = next(s for s in _code() if "def start_gateway" in s)
    assert "MIN_TOKENS_PER_SEC = 8" in gw and "model_id != MODEL_CHAIN[-1]" in gw   # الأخير في السلسلة معفى
    assert '(m.get("content") or "").strip()' in gw and 'm.get("reasoning_content") or ""' not in gw.split("def smoke_test")[1].split("ready, h, reply")[0].replace('m.get("reasoning_content") else', "")
    assert '"max_tokens": 8' in gw                    # تسخين قبل القياس
    assert "smoke_test(MODEL_ID)" in gw and "حُمّل لكن لا يصلح" in gw
