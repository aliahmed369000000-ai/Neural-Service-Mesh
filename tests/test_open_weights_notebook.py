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
    assert "حد 30 طلب/دقيقة" in src                                    # تحذير صريح للمالك
