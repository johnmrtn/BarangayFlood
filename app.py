
from flask import Flask, render_template, request
import joblib, json, pandas as pd, numpy as np
from pathlib import Path

app = Flask(__name__)
ROOT = Path(__file__).resolve().parent
model = joblib.load(ROOT / "model.joblib")
metrics = json.loads((ROOT / "metrics.json").read_text())
FEATURES = metrics["features"]
NUMERIC = metrics["numeric_features"]
CATEGORICAL = metrics["categorical_features"]
SOURCE = pd.read_csv(ROOT / "S3_barangay_flood_risk.csv")
RANGES = {c: (float(SOURCE[c].min()), float(SOURCE[c].max())) for c in NUMERIC}
OPTIONS = {c: sorted(SOURCE[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL}
CLASS_ORDER = ["Low", "Moderate", "High", "Severe"]

def top_features():
    return metrics["permutation_importance"][:5]

@app.route("/")
def index():
    return render_template("index.html", numeric=NUMERIC, categorical=CATEGORICAL,
                           ranges=RANGES, options=OPTIONS, classes=CLASS_ORDER, importance=top_features(),
                           error=None, prediction=None)

@app.route("/predict", methods=["POST"])
def predict():
    values, errors = {}, []
    for col in NUMERIC:
        raw = request.form.get(col, "").strip()
        try:
            val = float(raw)
            lo, hi = RANGES[col]
            if not np.isfinite(val) or val < lo or val > hi:
                errors.append(f"{col} must be between {lo:g} and {hi:g}.")
            values[col] = val
        except (TypeError, ValueError):
            errors.append(f"Enter a valid number for {col}.")
    for col in CATEGORICAL:
        val = request.form.get(col, "")
        if val not in OPTIONS[col]:
            errors.append(f"Choose a valid value for {col}.")
        values[col] = val
    if errors:
        return render_template("index.html", numeric=NUMERIC, categorical=CATEGORICAL,
            ranges=RANGES, options=OPTIONS, classes=CLASS_ORDER, importance=top_features(), error=" ".join(errors),
            prediction=None, submitted=request.form)
    row = pd.DataFrame([[values[c] for c in FEATURES]], columns=FEATURES)
    pred = str(model.predict(row)[0])
    probs = model.predict_proba(row)[0]
    class_probs = sorted(zip(model.classes_, probs), key=lambda x: x[1], reverse=True)
    prediction = {"label": pred, "confidence": float(max(probs))*100,
                  "probabilities": [(str(c), float(p)*100) for c,p in class_probs],
                  "explanation": top_features()}
    return render_template("index.html", numeric=NUMERIC, categorical=CATEGORICAL,
        ranges=RANGES, options=OPTIONS, classes=CLASS_ORDER, importance=top_features(), error=None,
        prediction=prediction, submitted=request.form)

@app.route("/about")
def about():
    return render_template("about.html", metrics=metrics)

@app.route("/health")
def health():
    return {"status":"ok"}

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
