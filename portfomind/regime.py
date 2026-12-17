"""Makine öğrenmesi ile risk rejimi tahmini (düşük/orta/yüksek) + SHAP açıklamaları."""
import numpy as np
import pandas as pd


def make_features(port_r, extra=None, horizon=21):
    """Gecikmeli volatilite, momentum, düşüş vb. özellikler; hedef: gelecek 'horizon' günün gerçekleşen
    volatilitesinin geçmiş dağılıma göre tercili (0/1/2). Sızıntı yok: özellikler t'ye kadar, hedef t+1..t+h."""
    df = pd.DataFrame(index=port_r.index)
    for w in (5, 21, 63):
        df[f"vol_{w}"] = port_r.rolling(w).std()
        df[f"mom_{w}"] = port_r.rolling(w).sum()
    df["vol_orani_5_63"] = df["vol_5"] / df["vol_63"]
    wealth = np.exp(port_r.cumsum())
    df["dusus_63"] = wealth / wealth.rolling(63).max() - 1
    df["abs_getiri"] = port_r.abs()
    # Ölçekten bağımsız özellikler: bugünkü volatilitenin son 1 yıl içindeki yüzdelik sırası (yalnız geçmiş)
    df["vol21_yuzdelik_252"] = df["vol_21"].rolling(252).rank(pct=True)
    df["vol_orani_21_252"] = df["vol_21"] / port_r.rolling(252).std()
    if extra is not None:
        for c in extra.columns:
            df[f"{c}_vol21"] = extra[c].rolling(21).std()
            df[f"{c}_mom21"] = extra[c].rolling(21).sum()
    fut_vol = port_r[::-1].rolling(horizon).std()[::-1].shift(-1)
    df["hedef_vol"] = fut_vol
    return df.dropna()


def label_regimes(train_vol, vol):
    q1, q2 = np.quantile(train_vol, [1 / 3, 2 / 3])
    return np.digitize(vol, [q1, q2])


def train_and_evaluate(df, n_splits=5, gap=21, seed=0):
    """Boşluklu zaman serisi çapraz doğrulama. Üç model aynı katlarda karşılaştırılır:
    - naif: bugünkü 21 günlük volatilite, eğitim eşikleriyle sınıflandırılır (rejim sürer varsayımı)
    - xgboost_v1: temel özellikler
    - xgboost_v2: tüm özellikler + naif sınıf (eğitim eşikleriyle, sızıntısız) + dengeli sınıf ağırlıkları
    """
    from sklearn.metrics import f1_score
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.utils.class_weight import compute_sample_weight
    from xgboost import XGBClassifier

    X_all = df.drop(columns="hedef_vol")
    base_cols = [c for c in X_all.columns if not c.startswith(("vol21_yuzdelik", "vol_orani_21_252"))
                 and not any(c.startswith(p) for p in ("usdtry", "endeks"))]
    scores = {"naif_f1": [], "xgboost_v1_f1": [], "xgboost_v2_f1": []}
    model = None
    params = dict(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5, random_state=seed, eval_metric="mlogloss")
    for tr, te in TimeSeriesSplit(n_splits=n_splits, gap=gap).split(X_all):
        thr_src = df["hedef_vol"].iloc[tr]
        y_tr = label_regimes(thr_src, thr_src)
        y_te = label_regimes(thr_src, df["hedef_vol"].iloc[te])
        naive_tr = label_regimes(thr_src, X_all["vol_21"].iloc[tr])
        naive_te = label_regimes(thr_src, X_all["vol_21"].iloc[te])
        scores["naif_f1"].append(f1_score(y_te, naive_te, average="macro"))

        m1 = XGBClassifier(**params).fit(X_all[base_cols].iloc[tr], y_tr)
        scores["xgboost_v1_f1"].append(f1_score(y_te, m1.predict(X_all[base_cols].iloc[te]), average="macro"))

        X2_tr = X_all.iloc[tr].assign(naif_sinif=naive_tr)
        X2_te = X_all.iloc[te].assign(naif_sinif=naive_te)
        model = XGBClassifier(**params).fit(X2_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
        scores["xgboost_v2_f1"].append(f1_score(y_te, model.predict(X2_te), average="macro"))
    out = {k: float(np.mean(v)) for k, v in scores.items()}
    out["katlar"] = {k: [round(float(x), 3) for x in v] for k, v in scores.items()}
    out["xgboost_f1"], out["naif_f1"] = out["xgboost_v2_f1"], out["naif_f1"]
    model.feature_names_ = list(X2_tr.columns)
    model.naive_thresholds_ = [float(x) for x in np.quantile(thr_src, [1 / 3, 2 / 3])]
    return model, out


def explain(model, X_last):
    """Son gözlem için SHAP değerleri: tahmin edilen sınıfa en çok katkı yapan özellikler."""
    import shap
    if "naif_sinif" in getattr(model, "feature_names_", []) and "naif_sinif" not in X_last.columns:
        X_last = X_last.assign(naif_sinif=np.digitize(X_last["vol_21"], model.naive_thresholds_))
    sv = shap.TreeExplainer(model).shap_values(X_last)
    pred = int(model.predict(X_last)[0])
    arr = np.asarray(sv)
    vals = arr[pred][0] if arr.ndim == 3 and arr.shape[0] == model.n_classes_ else arr[0, :, pred]
    s = pd.Series(vals, index=X_last.columns).sort_values(key=np.abs, ascending=False)
    return pred, s
