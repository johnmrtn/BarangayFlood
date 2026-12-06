# BarangayFlood — ML Final Project

A Flask web application for multiclass classification of `flood_risk_level` using the instructor-provided **synthetic** S3 Barangay Flood Risk dataset.

## Current experiment result
Selected model by 5-fold training CV macro-F1: **Random Forest**. Held-out test accuracy: **0.642**; macro-F1: **0.589**; macro ROC-AUC (OVR): **0.846**. See `metrics.json` and the About the Model page for all results.

## Project contents
- `BarangayFlood_ML_Notebook.ipynb` — EDA, preprocessing, 3 model comparisons, tuning, evaluation, interpretability, model persistence.
- `app.py` — Flask application with validated input form and prediction.
- `model.joblib` — trained preprocessing + selected classifier pipeline.
- `preprocessor.joblib` — saved preprocessing transformer.
- `metrics.json` — experiment results, class counts, feature importance.
- `S3_barangay_flood_risk.csv` — supplied dataset copy.
- `PROJECT_PROPOSAL.md` and `TECHNICAL_REPORT_DRAFT.md` — editable documentation drafts.
- `templates/`, `static/` — web interface and styles.

## Run locally
Use Python 3.10 or newer.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows
# .venv\Scripts\activate

pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000 in your browser.

## Re-train
Open the notebook in Jupyter or Google Colab. Upload the CSV into the notebook's working directory, run all cells, and save the resulting `model.joblib`. The supplied model file was trained using an 80/20 stratified split and 5-fold stratified CV with random_state 42.

## Deploy (Render example)
1. Push this folder to a GitHub repository.
2. Create a new Render **Web Service** connected to that repository.
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app` (`gunicorn` is included in requirements).
5. Set Python runtime to a version supported by your scikit-learn installation.
6. Test `/`, `/about`, and `/health` after deployment. Do not claim a live deployment until a real URL is created and tested.

For local testing, Flask's built-in server is sufficient. For hosted deployment, add `gunicorn` to requirements and use `gunicorn app:app`.

## Important educational-use limitation
The dataset is synthetic. The model output is a classroom demonstration, not a real flood forecast, official hazard map, evacuation instruction, or emergency warning. Do not use it for real-world disaster decisions. Any real-world version requires verified local data, external validation, domain-expert oversight, and an operational review by appropriate authorities.

## Before submission
- [ ] Add all group members' real names and actual contribution percentages.
- [ ] Run every notebook cell on the submission machine and verify outputs.
- [ ] Check the report's plots and discuss observed patterns in your own words.
- [ ] Include confusion matrix and per-class metrics in the final report.
- [ ] Test all form fields, invalid values, and app routes.
- [ ] Deploy and test a public URL or package the source code as required by the instructor.
- [ ] Prepare the AI-use statement required by the project instructions and disclose assistance accurately.

## Bonus features included
- **Prediction dashboard:** counts saved predictions by Low, Moderate, High, and Severe categories.
- **Prediction history:** stores individual and batch predictions in a local SQLite database (`prediction_history.db`).
- **Batch CSV prediction:** upload up to 1,000 rows (5 MB maximum); download the resulting CSV with predicted category and confidence. Use `/csv-template` to get a correctly structured sample file.
- **Dark mode:** theme preference is saved in the visitor's browser.

## Bonus feature routes
- `/dashboard` — prediction analytics
- `/history` — recent prediction history
- `/batch` — batch CSV upload
- `/csv-template` — download sample input CSV

## Deployment notes and privacy
This is a public educational demo with no user login. Anyone who can access the deployed site may view the shared prediction history and clear it. Do not enter personal or confidential information. SQLite history is stored on the host's filesystem; some free hosting plans use ephemeral storage, so history may disappear after a restart or redeployment. Persistent history requires a persistent disk or managed database. Set a strong `SECRET_KEY` environment variable in the hosting dashboard before deployment. The synthetic dataset and model are not suitable for real disaster decisions.

The saved model was serialized with scikit-learn 1.8.0, so `requirements.txt` pins that version to reduce model-loading compatibility warnings.
