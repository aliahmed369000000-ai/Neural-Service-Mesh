"""
ui_pages/qarar.py
تبويب «⚖️ قرار» — أداة دعم قرار مبنية على نماذج رياضية مستوحاة من بنى في آيات.
ليست فتوى ولا تضمن نتيجة. لا تُحفظ أي معطيات على الخادم: سجل القرارات في
st.session_state لجلسة الزائر فقط (التطبيق عام ومشترك بين الزوار).
"""
from __future__ import annotations

import streamlit as st

from core.qarar import decide, what_if, group

_SWAP = {"نعم": "yes", "لا": "no", "غير متأكد": "unsure"}

# أمثلة جاهزة تملأ النموذج (للتعرّف على الأداة فقط، أرقام وهمية)
_BASE_EX = {
    "qr_prior": 0.3, "qr_n": 3, "qr_l0": 5, "qr_l1": 5, "qr_l2": 3,
    "qr_req": 3000.0, "qr_cap": 5000.0, "qr_inc": 1500.0, "qr_sp": 1000.0,
    "qr_res": 9000.0, "qr_loss": 2000.0, "qr_m": 1, "qr_a0": "موافق", "qr_i0": 0.8,
    "qr_ubh": True, "qr_ben": 900.0, "qr_harm": 300.0, "qr_sw": "نعم",
    "qr_ustd": True, "qr_so": 60.0, "qr_sg": 60.0, "qr_uctx": True,
    "qr_other": "نعم", "qr_doc": "نعم", "qr_conf": "لا", "qr_solves": "لا",
    "qr_selfc": "نعم", "qr_und": "نعم", "qr_ahead": "نعم",
    "qr_ucf": False, "qr_cf": 0.5, "qr_prom": "لا", "qr_cons": "نعم", "qr_bk": "نعم",
}
_WEAK_EX = dict(_BASE_EX, **{
    "qr_prior": 0.05, "qr_n": 2, "qr_l0": 2, "qr_l1": 1.5, "qr_req": 8000.0,
    "qr_sp": 1300.0, "qr_res": 4000.0, "qr_loss": 4000.0, "qr_a0": "معارض",
    "qr_i0": 0.9, "qr_ben": 500.0, "qr_harm": 900.0, "qr_sw": "لا", "qr_so": 100.0,
    "qr_doc": "لا", "qr_conf": "نعم", "qr_und": "لا", "qr_ahead": "لا",
    "qr_ucf": True, "qr_cf": 0.95, "qr_prom": "نعم", "qr_cons": "لا", "qr_bk": "لا",
})


def _load_example(values):
    for k, v in values.items():
        st.session_state[k] = v


def render_qarar():
    st.markdown('<div class="section-header">⚖️ قرار — أداة دعم القرار</div>', unsafe_allow_html=True)
    st.caption(
        "ترتّب قرارك من عدة جهات مستوحاة من معاني آيات (التبيّن · الوسع · القوام · الشورى · "
        "النفع والضرر · تبادل الأدوار · ثبات المعيار · التوثيق · النزاع · تغيير النفس · العلم · النظر في الغد · العهد · معايرة الثقة). هي أداة ترتيب وليست فتوى ولا تحكم "
        "على الحلال والحرام، ولا تضمن نتيجة. أرقامك لا تُحفظ على الخادم."
    )

    _c1, _c2 = st.columns(2)
    _c1.button("🧪 مثال: قرار متماسك", key="qr_ex_ok", use_container_width=True,
               on_click=_load_example, args=(_BASE_EX,))
    _c2.button("🧪 مثال: قرار ضعيف", key="qr_ex_weak", use_container_width=True,
               on_click=_load_example, args=(_WEAK_EX,))
    st.caption("الأمثلة تملأ النموذج بأرقام وهمية لتفهم الأداة، ثم اضغط «احسب».")

    with st.form("qarar_form"):
        _t1, _t2, _t3 = st.tabs(["📌 الأساسيات (1–4)", "⚖️ العدل (5–7)", "🧭 السياق (8)"])
        with _t1:
            st.markdown("**1) التبيّن — هل المعلومة صحيحة؟**")
            prior = st.slider("احتمالك المبدئي أنها صحيحة", 0.01, 0.99, 0.2, key="qr_prior")
            n = int(st.number_input("عدد الأدلة المستقلة", 0, 10, 2, key="qr_n"))
            lrs = [
                st.select_slider(
                    f"قوة الدليل {i + 1}", [1, 1.5, 2, 5, 10], 2, key=f"qr_l{i}",
                    help="1 لا يفيد · 2 ضعيف · 5 قوي · 10 قوي جداً. تكرار الخبر من مصدر واحد ليس دليلاً مستقلاً.",
                )
                for i in range(n)
            ]
            use_cf = st.checkbox("أدخل ثقتك الحالية بصحة المعلومة", key="qr_ucf")
            conf_in = st.slider("ثقتك الحالية", 0.0, 1.0, 0.5, key="qr_cf",
                                help="تُقارَن بما تسنده أدلتك فعلاً (الإسراء 36–37 استئناساً).")
            st.markdown("**2) الوسع**")
            req = st.number_input("المطلوب (مال أو ساعات)", 0.0, value=1000.0, key="qr_req")
            cap = st.number_input("طاقتك المتاحة بالوحدة نفسها", 0.01, value=2000.0, key="qr_cap")
            st.markdown("**3) القوام**")
            inc = st.number_input("متوسط دخلك الشهري", 0.01, value=1500.0, key="qr_inc")
            sp = st.number_input("إنفاقك الشهري", 0.0, value=1000.0, key="qr_sp")
            res = st.number_input("مدخراتك", 0.0, value=3000.0, key="qr_res")
            loss = st.number_input("أسوأ خسارة محتملة من القرار", 0.0, value=1000.0, key="qr_loss")
            st.markdown("**4) الشورى**")
            m = int(st.number_input("عدد المستشارين", 0, 6, 0, key="qr_m"))
            adv = []
            for i in range(m):
                a = st.radio(f"رأي المستشار {i + 1}", ["موافق", "معارض"], horizontal=True, key=f"qr_a{i}")
                ind = st.slider(f"استقلاله {i + 1}", 0.0, 1.0, 0.7, key=f"qr_i{i}")
                adv.append((1 if a == "موافق" else -1, ind))
        with _t2:
            st.markdown("**5) النفع والضرر** (بنية المقارنة في البقرة 219 فقط)")
            use_bh = st.checkbox("أدخل النفع والضرر", key="qr_ubh")
            ben = st.number_input("النفع المتوقع", 0.0, value=0.0, key="qr_ben")
            harm = st.number_input("الضرر المتوقع", 0.0, value=0.0, key="qr_harm")
            st.markdown("**6) تبادل الأدوار** (النساء 135)")
            sw = st.radio("لو كنت الطرف الآخر أتقبل الحكم نفسه؟", ["لم أحدد", "نعم", "لا", "غير متأكد"],
                          horizontal=True, key="qr_sw")
            st.markdown("**7) ثبات المعيار** (المطففين)")
            use_std = st.checkbox("أدخل المعيارين", key="qr_ustd")
            so = st.number_input("ما تطلبه لنفسك", 0.0, value=0.0, key="qr_so")
            sg = st.number_input("ما تقدمه لغيرك", 0.0, value=0.0, key="qr_sg")
        with _t3:
            st.markdown("**8) التوثيق · النزاع · تغيير النفس** (البقرة 282 · الأنفال 46 · الرعد 11)")
            use_ctx = st.checkbox("أجب عن هذه الأسئلة", key="qr_uctx")
            other = st.radio("هل القرار التزام مع طرف آخر؟", ["لا", "نعم"], horizontal=True, key="qr_other")
            doc = st.radio("هل هو موثّق كتابةً؟", ["نعم", "لا"], horizontal=True, key="qr_doc")
            conf = st.radio("هل بين المعنيين نزاع قائم؟", ["لا", "نعم"], horizontal=True, key="qr_conf")
            solves = st.radio("هل القرار لمعالجة مشكلة؟", ["لا", "نعم"], horizontal=True, key="qr_solves")
            selfc = st.radio("هل ستغيّر شيئاً في سلوكك أنت؟", ["نعم", "لا"], horizontal=True, key="qr_selfc")
            und = st.radio("هل تفهم أساس القرار بنفسك؟ (الإسراء 36)", ["نعم", "لا"], horizontal=True, key="qr_und")
            ahead = st.radio("هل تصوّرت نتيجته بعد سنة؟ (الحشر 18)", ["نعم", "لا"], horizontal=True, key="qr_ahead")
            prom = st.radio("هل يخالف عهداً أو وعداً سابقاً؟ (الإسراء 34)", ["لا", "نعم"], horizontal=True, key="qr_prom")
            cons = st.radio("هل الطرف الآخر يعلم ما تعلمه ويقبل بحرية؟ (النساء 29)", ["نعم", "لا"], horizontal=True, key="qr_cons")
            bk = st.radio("هل لديك خطة بديلة إن فشل القرار؟ (الأنفال 60)", ["نعم", "لا"], horizontal=True, key="qr_bk")
        go = st.form_submit_button("احسب", use_container_width=True)

    if go:
        d = dict(prior=prior, lrs=lrs, required=req, capacity=cap, income_avg=inc,
                 spend=sp, reserve=res, worst_loss=loss, advisors=adv)
        if use_cf:
            d["confidence"] = conf_in
        if use_bh:
            d.update(benefit=ben, harm=harm)
        if sw != "لم أحدد":
            d["swap"] = _SWAP[sw]
        if use_std:
            d.update(std_self=so, std_other=sg)
        if use_ctx:
            d.update(other_party=(other == "نعم"), documented=(doc == "نعم"),
                     conflict=(conf == "نعم"), solves_problem=(solves == "نعم"),
                     self_change=(selfc == "نعم"), understands=(und == "نعم"),
                     looked_ahead=(ahead == "نعم"), breaks_promise=(prom == "نعم"),
                     mutual_consent=(cons == "نعم"), has_backup=(bk == "نعم"))
        verdict, reasons, todo = decide(d)
        (st.error if verdict == "قف" else st.warning if verdict == "تمهّل" else st.success)(
            f"النتيجة: {verdict}"
        )
        _g_r, _g_t = group(reasons), group(todo)
        for _cat in list(dict.fromkeys(list(_g_r) + list(_g_t))):
            st.markdown(f"**{_cat}**")
            for r in _g_r.get(_cat, []):
                st.write("•", r)
            for t in _g_t.get(_cat, []):
                st.write("❗", t)
        ww = what_if(d)
        if ww:
            st.markdown("**ما الذي يغيّر النتيجة؟**")
            for w in ww:
                st.write("؟", w)
        hist = st.session_state.setdefault("_qarar_history", [])
        hist.append(verdict)
        del hist[:-10]

    hist = st.session_state.get("_qarar_history")
    if hist:
        with st.expander("نتائج هذه الجلسة"):
            st.write(" ← ".join(reversed(hist)))
