"""Fraud detection: train a fraud detection model on synthetic transactions.

Run: python train.py
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TYPES = ["pos", "online", "atm", "transfer"]
CATEGORIES = ["grocery", "electronics", "travel", "gaming", "fashion", "crypto"]
COUNTRIES = ["IN", "US", "GB", "SG", "AE", "NG"]
NUMERIC = ["log_amount", "hour", "device_risk_score", "ip_risk_score"]
CATEGORICAL = ["transaction_type", "merchant_category", "country"]


def make_data(n=100_000, fraud_rate=0.01, seed=42):
    """Synthetic transactions, ordered in time."""
    rng = np.random.default_rng(seed)
    fraud = rng.random(n) < fraud_rate

    def pick(options, normal_p, fraud_p):
        return np.where(fraud, rng.choice(options, n, p=fraud_p),
                        rng.choice(options, n, p=normal_p))

    night = np.where(np.arange(24) < 6, 4.0, 1.0)
    hour = np.where(fraud, rng.choice(24, n, p=night / night.sum()),
                    np.clip(rng.normal(14, 4.5, n), 0, 23).astype(int))
    seconds = rng.integers(0, 90, n) * 86400 + hour * 3600 + rng.integers(0, 3600, n)

    df = pd.DataFrame({
        "timestamp": pd.Timestamp("2026-01-01") + pd.to_timedelta(seconds, unit="s"),
        "amount": np.where(fraud, rng.lognormal(4.8, 1.3, n), rng.lognormal(3.5, 1.0, n)).round(2),
        "transaction_type": pick(TYPES, [.50, .30, .10, .10], [.10, .55, .10, .25]),
        "merchant_category": pick(CATEGORIES, [.40, .15, .12, .10, .21, .02],
                                  [.08, .27, .15, .20, .10, .20]),
        "country": pick(COUNTRIES, [.70, .12, .07, .05, .05, .01],
                        [.35, .18, .12, .08, .09, .18]),
        "device_risk_score": np.where(fraud, rng.beta(5, 3.5, n), rng.beta(2, 8, n)),
        "ip_risk_score": np.where(fraud, rng.beta(4.5, 3.5, n), rng.beta(2, 8, n)),
        "is_fraud": fraud.astype(int),
    })
    return df.sort_values("timestamp").reset_index(drop=True)


def features(df):
    """Used for both training and prediction, so they always match."""
    out = df[CATEGORICAL + ["device_risk_score", "ip_risk_score"]].copy()
    out["log_amount"] = np.log1p(df["amount"])
    out["hour"] = pd.to_datetime(df["timestamp"]).dt.hour
    return out[NUMERIC + CATEGORICAL]


def evaluate(y, proba, threshold):
    y, flag = np.asarray(y) == 1, proba >= threshold
    tp, fp = (flag & y).sum(), (flag & ~y).sum()
    fn, tn = (~flag & y).sum(), (~flag & ~y).sum()
    return {"recall": float(tp / max(tp + fn, 1)),
            "precision": float(tp / max(tp + fp, 1)),
            "false_positive_rate": float(fp / max(fp + tn, 1)),
            "cost": int(25 * fn + fp)}  # a missed fraud costs 25x a false alert


def best_threshold(y, proba):
    """Cheapest threshold with recall > 80% and false positive rate < 5%."""
    options = [(t, evaluate(y, proba, t))
               for t in np.unique(np.quantile(proba, np.linspace(0, 1, 2001)))]
    good = [o for o in options
            if o[1]["recall"] > 0.80 and o[1]["false_positive_rate"] < 0.05]
    return float(min(good or options, key=lambda o: o[1]["cost"])[0])


def train():
    df = make_data()
    # Train on older data, tune on newer data, test on the newest.
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)
    parts = [df.iloc[:a], df.iloc[a:b], df.iloc[b:]]
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = [
        (features(p), p["is_fraud"]) for p in parts]

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=20, class_weight="balanced", random_state=42),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.05, random_state=42,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum())
    except ImportError:
        print("XGBoost not installed, skipping it")

    best_score = -1
    for name, model in models.items():
        prep = ColumnTransformer(
            [("num", StandardScaler(), NUMERIC),
             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])
        pipe = Pipeline([("prep", prep), ("model", model)]).fit(X_train, y_train)
        score = average_precision_score(y_val, pipe.predict_proba(X_val)[:, 1])
        print(f"{name}: validation PR-AUC = {score:.4f}")
        if score > best_score:
            best_name, best_pipe, best_score = name, pipe, score

    threshold = best_threshold(y_val, best_pipe.predict_proba(X_val)[:, 1])
    test_proba = best_pipe.predict_proba(X_test)[:, 1]
    metrics = evaluate(y_test, test_proba, threshold)
    metrics["pr_auc"] = float(average_precision_score(y_test, test_proba))

    return {
        "name": best_name, "pipeline": best_pipe, "threshold": threshold, "metrics": metrics,
        # "Typical" values used to explain predictions.
        "typical": {c: X_train[c].mode()[0] if c in CATEGORICAL else X_train[c].median()
                    for c in X_train.columns},
        "mean": best_pipe.named_steps["prep"].transform(X_train).mean(axis=0),
    }


def explain(bundle, X):
    """How much each feature pushed this one prediction up or down."""
    pipe, name = bundle["pipeline"], bundle["name"]
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]

    if name == "Random Forest":
        # Change in probability compared with a typical value (not SHAP).
        base = pipe.predict_proba(X)[0, 1]
        effect = {}
        for col in X.columns:
            changed = X.copy()
            changed[col] = [bundle["typical"][col]]
            effect[col] = base - pipe.predict_proba(changed)[0, 1]
        return pd.Series(effect), "Typical-value comparison"

    row = prep.transform(X)
    if name == "XGBoost":
        import xgboost as xgb
        values = model.get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0, :-1]
    else:
        values = model.coef_[0] * (row[0] - bundle["mean"])

    # Combine one-hot columns back into their original feature.
    names = list(NUMERIC)
    for col, cats in zip(CATEGORICAL, prep.named_transformers_["cat"].categories_):
        names += [col] * len(cats)
    return pd.Series(values, index=names).groupby(level=0).sum(), "SHAP values (log-odds)"


if __name__ == "__main__":
    bundle = train()
    joblib.dump(bundle, "model.joblib")
    print(f"\nBest model: {bundle['name']}  (threshold {bundle['threshold']:.3f})")
    for key, value in bundle["metrics"].items():
        print(f"{key}: {value:.4f}")
    print("Saved model.joblib")
