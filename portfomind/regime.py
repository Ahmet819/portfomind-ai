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
    """Zaman serisi çapraz doğrulama (boşluklu). XGBoost ile 'bugünkü rejim devam eder' karşılaştırması."""
    from sklearn.metrics import f1_score
    from sklearn.model_selection import TimeSeriesSplit
    from xgboost import XGBClassifier

    X = df.drop(columns="hedef_vol")
    scores = {"xgboost_f1": [], "naif_f1": []}
    model = None
    for tr, te in TimeSeriesSplit(n_splits=n_splits, gap=gap).split(X):
        y_tr = label_regimes(df["hedef_vol"].iloc[tr], df["hedef_vol"].iloc[tr])
        y_te = label_regimes(df["hedef_vol"].iloc[tr], df["hedef_vol"].iloc[te])
        model = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, random_state=seed, eval_metric="mlogloss")
        model.fit(X.iloc[tr], y_tr)
        scores["xgboost_f1"].append(f1_score(y_te, model.predict(X.iloc[te]), average="macro"))
        naive = label_regimes(df["hedef_vol"].iloc[tr], X["vol_21"].iloc[te])
        scores["naif_f1"].append(f1_score(y_te, naive, average="macro"))
    return model, {k: float(np.mean(v)) for k, v in scores.items()}


def explain(model, X_last):
    """Son gözlem için SHAP değerleri: tahmin edilen sınıfa en çok katkı yapan özellikler."""
    import shap
    sv = shap.TreeExplainer(model).shap_values(X_last)
    pred = int(model.predict(X_last)[0])
    arr = np.asarray(sv)
    vals = arr[pred][0] if arr.ndim == 3 and arr.shape[0] == model.n_classes_ else arr[0, :, pred]
    s = pd.Series(vals, index=X_last.columns).sort_values(key=np.abs, ascending=False)
    return pred, s
