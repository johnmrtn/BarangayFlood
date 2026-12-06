from flask import Flask, render_template, request, redirect, url_for, flash, send_file
import joblib, json, pandas as pd, numpy as np, sqlite3, io, csv, os
from pathlib import Path
from datetime import datetime, timezone

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "local-demo-key-change-before-deployment")
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "prediction_history.db"
model = joblib.load(ROOT / "model.joblib")
metrics = json.loads((ROOT / "metrics.json").read_text())
FEATURES = metrics["features"]
NUMERIC = metrics["numeric_features"]
CATEGORICAL = metrics["categorical_features"]
SOURCE = pd.read_csv(ROOT / "S3_barangay_flood_risk.csv")
RANGES = {c: (float(SOURCE[c].min()), float(SOURCE[c].max())) for c in NUMERIC}
OPTIONS = {c: sorted(SOURCE[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL}
CLASS_ORDER = ["Low", "Moderate", "High", "Severe"]

def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            inputs_json TEXT NOT NULL,
            predicted_risk TEXT NOT NULL,
            confidence REAL NOT NULL
        )""")

def top_features():
    return metrics["permutation_importance"][:5]

def validate_values(raw_values):
    values, errors = {}, []
    for col in NUMERIC:
        try:
            val = float(raw_values.get(col, ""))
            lo, hi = RANGES[col]
            if not np.isfinite(val) or val < lo or val > hi:
                errors.append(f"{col} must be between {lo:g} and {hi:g}.")
            values[col] = val
        except (TypeError, ValueError):
            errors.append(f"Enter a valid number for {col}.")
    for col in CATEGORICAL:
        val = str(raw_values.get(col, ""))
        if val not in OPTIONS[col]:
            errors.append(f"Choose a valid value for {col}.")
        values[col] = val
    return values, errors

def make_prediction(values):
    row = pd.DataFrame([[values[c] for c in FEATURES]], columns=FEATURES)
    probs = model.predict_proba(row)[0]
    pred = str(model.classes_[int(np.argmax(probs))])
    confidence = float(np.max(probs)) * 100
    return pred, confidence, {str(c): float(p) * 100 for c, p in zip(model.classes_, probs)}

def save_prediction(values, pred, confidence):
    with db() as conn:
        conn.execute(
            "INSERT INTO predictions(created_at, inputs_json, predicted_risk, confidence) VALUES (?, ?, ?, ?)",
            (datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
             json.dumps(values), pred, confidence)
        )

@app.route("/")
def index():
    return render_template("index.html", numeric=NUMERIC, categorical=CATEGORICAL,
        ranges=RANGES, options=OPTIONS, importance=top_features(),
        error=None, prediction=None)

@app.route("/predict", methods=["POST"])
def predict():
    values, errors = validate_values(request.form)
    if errors:
        return render_template("index.html", numeric=NUMERIC, categorical=CATEGORICAL,
            ranges=RANGES, options=OPTIONS, importance=top_features(),
            error=" ".join(errors), prediction=None, submitted=request.form)
    pred, confidence, probabilities = make_prediction(values)
    save_prediction(values, pred, confidence)
    ordered = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    prediction = {"label": pred, "confidence": confidence,
        "probabilities": ordered, "explanation": top_features()}
    return render_template("index.html", numeric=NUMERIC, categorical=CATEGORICAL,
        ranges=RANGES, options=OPTIONS, importance=top_features(), error=None,
        prediction=prediction, submitted=request.form)

@app.route("/batch", methods=["GET", "POST"])
def batch():
    result = None
    error = None
    if request.method == "POST":
        upload = request.files.get("file")
        if not upload or not upload.filename.lower().endswith(".csv"):
            error = "Please select a CSV file."
        else:
            try:
                frame = pd.read_csv(upload)
                missing = [c for c in FEATURES if c not in frame.columns]
                if missing:
                    error = "CSV is missing required columns: " + ", ".join(missing)
                elif frame.empty:
                    error = "The CSV file has no data rows."
                elif len(frame) > 1000:
                    error = "Please upload no more than 1,000 rows at a time."
                else:
                    outputs = []
                    for idx, row in frame.iterrows():
                        raw = {c: row[c] for c in FEATURES}
                        values, errs = validate_values(raw)
                        if errs:
                            error = f"Row {idx + 2}: " + " ".join(errs)
                            break
                        pred, conf, probs = make_prediction(values)
                        outputs.append({**raw, "predicted_flood_risk": pred,
                                        "confidence_percent": round(conf, 2)})
                        save_prediction(values, pred, conf)
                    if not error:
                        out = pd.DataFrame(outputs)
                        buffer = io.BytesIO()
                        out.to_csv(buffer, index=False)
                        buffer.seek(0)
                        result = send_file(buffer, mimetype="text/csv", as_attachment=True,
                            download_name="barangayflood_predictions.csv")
            except Exception as exc:
                error = f"Could not process this CSV: {exc}"
    return result if result else render_template("batch.html", features=FEATURES, error=error)

@app.route("/csv-template")
def csv_template():
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(FEATURES)
    example = SOURCE.iloc[0]
    writer.writerow([example[c] for c in FEATURES])
    mem = io.BytesIO(buffer.getvalue().encode("utf-8"))
    return send_file(mem, mimetype="text/csv", as_attachment=True, download_name="barangayflood_input_template.csv")

@app.route("/dashboard")
def dashboard():
    with db() as conn:
        rows = conn.execute("SELECT predicted_risk, COUNT(*) AS total FROM predictions GROUP BY predicted_risk").fetchall()
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        recent = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 8").fetchall()
    counts = {c: 0 for c in CLASS_ORDER}
    for r in rows:
        counts[r["predicted_risk"]] = r["total"]
    return render_template("dashboard.html", counts=counts, total=total, recent=recent)

@app.route("/history")
def history():
    with db() as conn:
        rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 100").fetchall()
    return render_template("history.html", rows=rows)

@app.route("/history/clear", methods=["POST"])
def clear_history():
    with db() as conn:
        conn.execute("DELETE FROM predictions")
    flash("Prediction history cleared.")
    return redirect(url_for("history"))

@app.route("/about")
def about():
    return render_template("about.html", metrics=metrics)

@app.route("/health")
def health():
    return {"status": "ok"}

init_db()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
