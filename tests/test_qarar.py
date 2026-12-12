"""اختبارات «قرار» — منطق نقي بلا مفاتيح API ولا شبكة."""
from core.qarar import decide, tabayyun, what_if, group, ORDER

BASE = dict(prior=0.3, lrs=[5, 5, 3], required=3000, capacity=5000,
            income_avg=1500, spend=1000, reserve=9000, worst_loss=2000, advisors=[(1, 0.8)])


def test_sound_decision():
    assert decide(BASE)[0] == "الأرجح أن القرار سليم من هذه الجهات"


def test_ruin_stops():
    d = dict(BASE, worst_loss=20000)
    assert decide(d)[0] == "قف"


def test_over_capacity_waits():
    assert decide(dict(BASE, required=9000))[0] == "تمهّل"


def test_tabayyun_independent_evidence():
    post, ok = tabayyun(0.01, [5, 5, 5, 5, 5])
    assert ok and post > 0.95
    assert not tabayyun(0.01, [1.5, 1.5])[1]


def test_new_checks():
    assert decide(dict(BASE, benefit=1, harm=2))[0] == "تمهّل"
    assert decide(dict(BASE, swap="no"))[0] == "تمهّل"
    assert decide(dict(BASE, std_self=100, std_other=60))[0] == "تمهّل"
    assert decide(dict(BASE, benefit=2, harm=1, swap="yes", std_self=60, std_other=60))[0].startswith("الأرجح")


def test_context_checks():
    assert decide(dict(BASE, other_party=True, documented=False))[0] == "تمهّل"
    assert decide(dict(BASE, other_party=True, documented=True))[0].startswith("الأرجح")
    assert decide(dict(BASE, conflict=True))[0] == "تمهّل"
    assert decide(dict(BASE, solves_problem=True, self_change=False))[0] == "تمهّل"
    assert decide(dict(BASE, solves_problem=True, self_change=True))[0].startswith("الأرجح")


def test_knowledge_and_foresight():
    assert decide(dict(BASE, understands=False))[0] == "تمهّل"
    assert decide(dict(BASE, looked_ahead=False))[0] == "تمهّل"
    assert decide(dict(BASE, understands=True, looked_ahead=True))[0].startswith("الأرجح")


def test_promise_and_overconfidence():
    assert decide(dict(BASE, breaks_promise=True))[0] == "تمهّل"
    assert decide(dict(BASE, breaks_promise=False))[0].startswith("الأرجح")
    # BASE posterior ~97%: ثقة 100% لا تتجاوز الفرق المسموح
    assert decide(dict(BASE, confidence=1.0))[0].startswith("الأرجح")
    weak = dict(BASE, prior=0.05, lrs=[2], confidence=0.95)
    assert decide(weak)[0] == "تمهّل"
    assert any("ثقتك المعلنة" in x for x in decide(weak)[2])


def test_edge_inputs_do_not_crash():
    for prior in (0, 1):
        assert decide(dict(BASE, prior=prior))[0] in ("قف", "تمهّل", "الأرجح أن القرار سليم من هذه الجهات")
    assert decide(dict(BASE, prior=0.01, lrs=[0, 2, 0, 5]))[0] == "تمهّل"
    assert decide(dict(BASE, capacity=0, income_avg=0, spend=0))[0] in ("قف", "تمهّل")
    what_if(dict(BASE, prior=1, lrs=[]))


def test_every_message_gets_a_category():
    full = dict(BASE, prior=0.05, lrs=[2], required=9000, worst_loss=20000, spend=2000,
                advisors=[(-1, 1)], benefit=1, harm=2, swap="no", std_self=100, std_other=60,
                confidence=0.95, other_party=True, documented=False, conflict=True,
                solves_problem=True, self_change=False, understands=False,
                looked_ahead=False, breaks_promise=True, mutual_consent=False, has_backup=False)
    _, reasons, todo = decide(full)
    for m in reasons + todo:
        assert m.cat in ORDER[:3], m
    assert len(group(todo)) == 3


def test_execute_note_is_general():
    _, reasons, _ = decide(BASE)
    note = [r for r in reasons if "آل عمران 159" in r][0]
    assert note.cat == "عام"


def test_negative_runway_wording():
    _, reasons, _ = decide(dict(BASE, worst_loss=20000))
    txt = " ".join(reasons)
    assert "تتجاوز مدخراتك" in txt and "-" not in txt.split("تتجاوز مدخراتك")[1].split("شهراً")[0]
    _, ok_reasons, _ = decide(BASE)
    assert any("يبقى مدخر يكفي" in r for r in ok_reasons)


def test_consent_and_backup():
    assert decide(dict(BASE, mutual_consent=False))[0] == "تمهّل"
    assert decide(dict(BASE, has_backup=False))[0] == "تمهّل"
    assert decide(dict(BASE, mutual_consent=True, has_backup=True))[0].startswith("الأرجح")


def test_execute_note_only_when_sound():
    assert any("آل عمران 159" in r for r in decide(BASE)[1])
    assert not any("آل عمران 159" in r for r in decide(dict(BASE, conflict=True))[1])


def test_what_if_returns_list():
    assert isinstance(what_if(dict(BASE, required=9000)), list)


def test_page_renders_and_computes():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_page).run(timeout=30)
    assert not at.exception
    at.button[-1].click().run(timeout=30)
    assert not at.exception
    assert any("النتيجة" in w.value for w in list(at.warning) + list(at.success) + list(at.error))


def _page():
    from ui_pages.qarar import render_qarar
    render_qarar()


def _example_page():
    from ui_pages.qarar import render_qarar
    render_qarar()


def _run_example(key):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_example_page).run(timeout=30)
    at.button(key=key).click().run(timeout=30)
    at.button[-1].click().run(timeout=30)
    assert not at.exception
    return [w.value for w in list(at.warning) + list(at.success) + list(at.error)]


def test_example_buttons_give_expected_verdicts():
    assert _run_example("qr_ex_ok") == ["النتيجة: الأرجح أن القرار سليم من هذه الجهات"]
    assert _run_example("qr_ex_weak") == ["النتيجة: تمهّل"]
