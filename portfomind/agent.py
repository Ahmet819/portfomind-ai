"""Hesaplamaya dayalı karar destek ajanı.

Ajan serbest sohbet etmez: hesaplama motorundaki araçları çağırır, yalnızca bu araçların ürettiği sayılarla
rapor yazar. Rapor yayımlanmadan önce içindeki her sayı araç çıktılarıyla karşılaştırılır (doğrulama katmanı);
uyuşmayan bir sayı varsa rapor reddedilir ve şablon rapora dönülür. LLM (ANTHROPIC_API_KEY varsa) isteğe bağlıdır.
"""
import json
import os
import re

import numpy as np

from . import risk, stress, optimize

DISCLAIMER = "Bu rapor yatırım tavsiyesi değildir; bilgilendirme ve karar destek amaçlıdır."


class Toolbox:
    def __init__(self, returns, weights, alpha=0.95):
        self.returns, self.weights, self.alpha = returns, np.asarray(weights, float), alpha
        self.log = {}

    def risk_summary(self):
        self.log["risk_summary"] = risk.summary(self.returns, self.weights, self.alpha)
        return self.log["risk_summary"]

    def stress_tests(self):
        self.log["stress_tests"] = {"tarihsel": stress.historical_scenarios(self.returns, self.weights),
                                    "sok": stress.shock_scenario(self.returns, self.weights)}
        return self.log["stress_tests"]

    def suggest_weights(self, max_weight=0.4):
        w = optimize.min_cvar(self.returns, self.alpha, max_weight)
        new = risk.summary(self.returns, w, self.alpha)
        self.log["suggest_weights"] = {"agirliklar": dict(zip(self.returns.columns, map(float, w))),
                                       "yeni_cvar_1g": new["cvar_tarihsel_1g"],
                                       "yeni_yillik_volatilite": new["yillik_volatilite"]}
        return self.log["suggest_weights"]


def _numbers(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _numbers(v)
    elif isinstance(obj, (int, float, np.floating)):
        yield float(obj)


def allowed_values(log):
    """Raporda kullanılabilecek sayılar: araç çıktıları ve yüzde biçimleri (2 ondalık)."""
    vals = set()
    for x in _numbers(log):
        for v in (x, 100 * x):
            vals.add(round(v, 2))
            vals.add(round(v, 1))
            vals.add(round(v, 0))
    return vals


def verify_report(text, log):
    """Rapordaki tüm sayıların araç çıktılarından türetildiğini kontrol eder. (geçti_mi, uyuşmayanlar)"""
    ok = allowed_values(log) | {95.0, 99.0, 1.0, 5.0, 21.0, 0.0}
    bad = []
    for m in re.findall(r"-?\d+(?:[.,]\d+)?", text):
        v = float(m.replace(",", "."))
        if round(v, 2) not in ok and round(v, 1) not in ok and round(v, 0) not in ok:
            bad.append(m)
    return len(bad) == 0, bad


def template_report(log):
    r = log["risk_summary"]
    top = max(r["risk_katkisi"], key=r["risk_katkisi"].get)
    lines = [
        f"Portföyün yıllık volatilitesi %{100*r['yillik_volatilite']:.2f}, Sharpe oranı {r['sharpe']:.2f}.",
        f"%{100*r['guven_duzeyi']:.0f} güven düzeyinde 1 günlük tarihsel VaR %{100*r['var_tarihsel_1g']:.2f}, "
        f"CVaR %{100*r['cvar_tarihsel_1g']:.2f}.",
        f"Dönem içindeki en büyük düşüş %{100*r['maks_dusus']:.2f}.",
        f"Toplam riske en çok katkı yapan varlık {top} (%{100*r['risk_katkisi'][top]:.2f}).",
    ]
    if "stress_tests" in log:
        s = log["stress_tests"]["sok"]
        lines.append(f"Volatilitenin {s['vol_carpani']:.0f} katına çıktığı şok senaryosunda 1 günlük CVaR %{100*s['cvar_1g']:.2f}.")
    if "suggest_weights" in log:
        g = log["suggest_weights"]
        lines.append(f"CVaR'ı en aza indiren ağırlıklarla 1 günlük CVaR %{100*g['yeni_cvar_1g']:.2f} olur.")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def llm_report(log, model="claude-sonnet-4-5"):
    import anthropic
    client = anthropic.Anthropic()
    prompt = ("Aşağıdaki JSON, bir portföy risk motorunun gerçek çıktılarıdır. Bunları bireysel yatırımcıya "
              "Türkçe, sade ve kısa bir rapor olarak açıkla. YALNIZCA JSON'daki sayıları kullan (yüzdeye çevirebilirsin), "
              "yeni sayı üretme, al-sat tavsiyesi verme.\n\n" + json.dumps(log, ensure_ascii=False, default=float))
    msg = client.messages.create(model=model, max_tokens=800, messages=[{"role": "user", "content": prompt}])
    return msg.content[0].text


def run_agent(returns, weights, alpha=0.95, use_llm=None):
    tb = Toolbox(returns, weights, alpha)
    tb.risk_summary(); tb.stress_tests(); tb.suggest_weights()
    use_llm = bool(os.environ.get("ANTHROPIC_API_KEY")) if use_llm is None else use_llm
    source = "sablon"
    text = template_report(tb.log)
    if use_llm:
        try:
            cand = llm_report(tb.log)
            ok, bad = verify_report(cand, tb.log)
            if ok:
                text, source = cand + "\n" + DISCLAIMER, "llm_dogrulandi"
            else:
                source = f"llm_reddedildi({len(bad)} uyuşmayan sayı)"
        except Exception as e:  # ağ/anahtar hatası: şablona dön
            source = f"llm_hata:{type(e).__name__}"
    ok, bad = verify_report(text, tb.log)
    return {"rapor": text, "kaynak": source, "dogrulama_gecti": ok, "uyusmayan": bad, "arac_ciktilari": tb.log}
