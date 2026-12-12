# -*- coding: utf-8 -*-
"""core/qarar.py — منطق «قرار»: أداة دعم قرار تعتمد على نماذج رياضية مستوحاة
من بنى لغوية/منطقية في آيات (التبيّن، الوسع، القوام، الشورى، البقرة 219 و282،
النساء 135، المطففين، الأنفال 46، الرعد 11، الإسراء 34 و36، الحشر 18، النساء 29، الأنفال 60). نماذج ترتيب
وليست فتوى ولا حكماً شرعياً ولا تضمن نتيجة. دوال نقية بلا إدخال/إخراج ولا ملفات،
فلا حالة مشتركة بين الزوار."""
import math

MIN_RUNWAY = 3  # أشهر؛ حدّ أدنى مفترض قابل للتعديل

# تصنيف الرسائل تحت ثلاثة عناوين لتسهيل القراءة (يعتمد على كلمات مفتاحية في نص
# الرسالة؛ اختبار في tests/test_qarar.py يتأكد أن كل رسالة تحصل على تصنيف).
ORDER = ("المعرفة", "القدرة", "العدل", "عام")
_CATS = (
    ("المعرفة", ("التبيّن", "الأدلة", "المستشار", "الشورى", "الإسراء 36", "ثقتك", "الرعد 11")),
    ("القدرة", ("السعة", "المطلوب", "القوام", "مدخر", "خسارة", "الإنفاق", "إنفاقك", "الحشر 18", "هلاك", "الأنفال 60")),
    ("العدل", ("النفع", "الضرر", "الأدوار", "المعيار", "معيارك", "الطرف الآخر", "البقرة 282", "الأنفال 46", "الإسراء 34", "النساء 29")),
)


class Msg(str):
    """نص رسالة يحمل تصنيفه في الخاصية cat (يبقى نصاً عادياً في كل استعمال آخر)."""
    cat = "عام"


def _tag(text):
    m = Msg(text)
    for cat, keys in _CATS:
        if any(k in text for k in keys):
            m.cat = cat
            break
    return m


def group(items):
    """يجمع الرسائل حسب التصنيف بالترتيب: المعرفة ثم القدرة ثم العدل ثم عام."""
    out = {c: [] for c in ORDER}
    for it in items:
        out[getattr(it, "cat", "عام")].append(it)
    return {c: v for c, v in out.items() if v}

def tabayyun(prior, lrs, target=0.95):
    """التبيّن: odds_post = odds_prior * prod(LR). كل LR لدليل مستقل (1 = لا يفيد)."""
    prior = min(max(prior, 1e-6), 1 - 1e-6)      # حماية من القسمة على صفر عند 0 أو 1
    odds = prior / (1 - prior)
    for lr in lrs:
        odds *= max(lr, 1e-6)                    # قوة الدليل لا تكون صفراً
    post = odds / (1 + odds)
    return post, post >= target

def wus(required, capacity):
    """السعة: T <= C."""
    return required / capacity if capacity > 0 else math.inf

def qawam(monthly_income_avg, monthly_spend, reserve, worst_loss, low_income_months=6):
    """القوام + فحص الهلاك: هل الإنفاق ≤ متوسط الدخل؟ وهل الخسارة القصوى تُبقي مدخراً؟"""
    spend_ratio = monthly_spend / monthly_income_avg if monthly_income_avg > 0 else math.inf
    runway = (reserve - worst_loss) / monthly_spend if monthly_spend > 0 else math.inf
    return spend_ratio, runway, runway >= MIN_RUNWAY

def shura(advisors):
    """الشورى: advisors = قائمة (رأي: +1/-1, استقلال 0..1). متوسط موزون بالاستقلال."""
    w = sum(a[1] for a in advisors)
    return sum(a[0] * a[1] for a in advisors) / w if w else 0.0

def decide(d):
    reasons, stops, waits = [], [], []
    post, ok = tabayyun(d["prior"], d["lrs"], d.get("target", 0.95))
    reasons.append(f"التبيّن: احتمال صحة المعلومة بعد الأدلة = {post:.0%} (الهدف {d.get('target',0.95):.0%})")
    if not ok:
        odds_now = max(post / (1 - post), 1e-12)
        need = math.log((d.get("target", 0.95) / (1 - d.get("target", 0.95))) / odds_now) / math.log(5)
        waits.append(f"الأدلة غير كافية؛ تقريباً {max(1, math.ceil(need))} دليل قوي مستقل إضافي (LR≈5)")
    r = wus(d["required"], d["capacity"])
    reasons.append(f"السعة: المطلوب/الطاقة = {r:.2f}")
    if r > 1: waits.append("المطلوب فوق طاقتك؛ قلّله أو أجّله أو اطلب عوناً")
    sr, runway, safe = qawam(d["income_avg"], d["spend"], d["reserve"], d["worst_loss"])
    reasons.append(f"القوام: الإنفاق = {sr:.0%} من متوسط الدخل")
    if runway >= 0:
        reasons.append(f"بعد أسوأ خسارة يبقى مدخر يكفي {runway:.1f} شهراً")
    else:
        reasons.append(f"أسوأ خسارة تتجاوز مدخراتك بما يعادل {-runway:.1f} شهراً من إنفاقك")
    if runway < 0: stops.append("أسوأ سيناريو يتجاوز مدخراتك: خطر هلاك؛ لا تقدم")
    elif not safe: waits.append("بعد أسوأ خسارة يبقى أقل من 3 أشهر؛ قلّل الحجم")
    if sr > 1: waits.append("إنفاقك فوق متوسط دخلك")
    if d.get("advisors"):
        s = shura(d["advisors"])
        reasons.append(f"الشورى: ميل المستشارين المستقلين = {s:+.2f} (+1 موافقة تامة)")
        if s < 0: waits.append("غالبية المستشارين المستقلين ضد القرار؛ افهم أسبابهم")
    # البقرة 219: مقارنة النفع بالضرر (بنية المقارنة فقط، لا حكم شرعي)
    if d.get("benefit") is not None and d.get("harm") is not None:
        reasons.append(f"النفع مقابل الضرر: النفع المتوقع {d['benefit']:g} والضرر المتوقع {d['harm']:g}")
        if d["harm"] > d["benefit"]:
            waits.append("الضرر المتوقع أكبر من النفع المتوقع")
    # النساء 135: اختبار تبادل الأدوار
    if d.get("swap") is not None:
        reasons.append("تبادل الأدوار: " + {"yes": "كنت ستقبل الحكم نفسه", "no": "لن تقبله لو كنت الطرف الآخر", "unsure": "غير متأكد"}[d["swap"]])
        if d["swap"] == "no": waits.append("لن تقبل الحكم نفسه لو كنت الطرف الآخر؛ راجع عدالة القرار")
        elif d["swap"] == "unsure": waits.append("غير متأكد من عدالته لو انقلبت الأدوار؛ اسأل الطرف الآخر")
    # المطففين: ثبات المعيار
    if d.get("std_self") is not None and d.get("std_other") is not None and d["std_other"] > 0:
        gap = abs(d["std_self"] - d["std_other"]) / d["std_other"]
        reasons.append(f"ثبات المعيار: الفرق بين ما تطلبه وما تعطيه = {gap:.0%}")
        if gap > 0.2: waits.append("معيارك لنفسك يختلف عن معيارك لغيرك بأكثر من 20%")
    # البقرة 282: التوثيق — الكتابة "أقسط وأقوم للشهادة وأدنى ألا ترتابوا"
    if d.get("other_party") and d.get("documented") is False:
        waits.append("التزام مع طرف آخر بلا توثيق مكتوب؛ وثّقه (البقرة 282)")
    # الأنفال 46: "ولا تنازعوا فتفشلوا"
    if d.get("conflict"):
        waits.append("نزاع قائم بين المعنيين بالقرار؛ عالجه قبل التنفيذ (الأنفال 46)")
    # الإسراء 36: "ولا تقف ما ليس لك به علم"
    if d.get("understands") is False:
        waits.append("لا تفهم أساس القرار بنفسك؛ تعلّم أو استعن بمختص قبل الإقدام (الإسراء 36)")
    # الحشر 18: "ولتنظر نفس ما قدمت لغد"
    if d.get("looked_ahead") is False:
        waits.append("لم تتصوّر نتيجة القرار بعد سنة؛ اكتب أسوأ وأفضل ما قد يكون عليه الحال غداً وبعد سنة (الحشر 18)")
    # النساء 29: "إلا أن تكون تجارة عن تراضٍ منكم" — بنية التراضي والعلم المتبادل فقط
    if d.get("mutual_consent") is False:
        waits.append("الطرف الآخر لا يعلم ما تعلمه أو لا يقبل بحرية؛ اجعل الاتفاق عن تراضٍ وبوضوح (النساء 29)")
    # الأنفال 60 (استئناساً): "وأعدّوا لهم ما استطعتم"
    if d.get("has_backup") is False:
        waits.append("لا توجد خطة بديلة إن فشل القرار؛ أعدّ ما تستطيع (الأنفال 60 استئناساً)")
    # الإسراء 34: "وأوفوا بالعهد إن العهد كان مسؤولاً"
    if d.get("breaks_promise") is True:
        waits.append("القرار يخالف عهداً أو وعداً سابقاً؛ راجع التزامك أو تحلّل منه صراحةً مع صاحبه (الإسراء 34)")
    # الإسراء 36–37 (استئناس): الثقة المعلنة يجب ألا تفوق ما تسنده الأدلة
    if d.get("confidence") is not None and d["confidence"] - post > 0.25:
        waits.append(f"ثقتك المعلنة ({d['confidence']:.0%}) أعلى مما تسنده أدلتك ({post:.0%})؛ خفّض ثقتك أو أضف أدلة (الإسراء 36–37 استئناساً)")
    # الرعد 11: تغيير ما بالنفس شرط لتغيّر الحال (بنية الشرط فقط)
    if d.get("solves_problem") and d.get("self_change") is False:
        waits.append("القرار يعالج مشكلة دون تغيير في سلوكك الذي أسهم فيها؛ حدّد ما ستغيّره بنفسك (الرعد 11)")
    verdict = "قف" if stops else ("تمهّل" if waits else "الأرجح أن القرار سليم من هذه الجهات")
    if not stops and not waits:
        reasons.append("اجتاز القرار الفحوص التي أدخلتها: اعزم ونفّذ ولا تؤجّل بلا سبب (آل عمران 159: فإذا عزمت فتوكل)")
    return verdict, [_tag(x) for x in reasons], [_tag(x) for x in stops + waits]

def what_if(d):
    """تحليل حساسية: أي تغيير واحد في معطياتك يقلب النتيجة؟"""
    base = decide(d)[0]
    out = []
    tests = [("اخفض المطلوب إلى النصف", "required", lambda v: v * 0.5),
             ("اخفض أسوأ خسارة إلى النصف", "worst_loss", lambda v: v * 0.5),
             ("ارفع المدخرات 50%", "reserve", lambda v: v * 1.5),
             ("اخفض الإنفاق 20%", "spend", lambda v: v * 0.8)]
    for label, key, f in tests:
        d2 = dict(d); d2[key] = f(d[key])
        v = decide(d2)[0]
        if v != base: out.append(f"{label} → تصبح النتيجة: {v}")
    d2 = dict(d); d2["lrs"] = list(d["lrs"]) + [5, 5]
    v = decide(d2)[0]
    if v != base: out.append(f"أضف دليلين قويين مستقلين → تصبح النتيجة: {v}")
    return out
