# Project Proposal: BarangayFlood

## Problem statement
Flood risk differs across locations because of environmental and community conditions. A non-technical user may need a simple way to explore how a supplied set of indicators maps to the risk categories represented in a dataset. This project develops a machine-learning prototype that classifies a barangay record as Low, Moderate, High, or Severe using the instructor-provided synthetic dataset.

## Dataset and target
The project uses **S3_barangay_flood_risk.csv**, an instructor-provided synthetic dataset with 1,800 rows and 13 columns. The target is `flood_risk_level`. `barangay_id` is an identifier and is excluded from model features. The remaining 11 variables are used as predictors. The class counts are {"Low": 810, "Moderate": 540, "High": 306, "Severe": 144}. The dataset has 0 missing values in the supplied CSV.

## Users and intended use
Target users are students, instructors, and users evaluating a classroom prototype. The app accepts site and environmental indicators and returns a predicted class with class probabilities. Because the data are synthetic, the output is educational only and is not an operational warning or a basis for evacuation, construction, or emergency decisions.

## Planned methodology and algorithms
An 80/20 stratified train/test split (random_state=42) reserves a held-out test set. Training data are evaluated with 5-fold stratified cross-validation. A preprocessing pipeline imputes numeric values with the median, scales numeric features, imputes categorical values with the most frequent category, and one-hot encodes categories. GridSearchCV tunes three algorithms: Decision Tree (baseline), Random Forest, and K-Nearest Neighbors. The model with the highest mean cross-validation macro-F1 is selected. The final test set is used once for reported performance. Permutation importance is used for global feature interpretation.

## Platform
A Flask web application provides an input form, validation, predicted category, class probabilities, and an About the Model page with dataset details and test metrics. The saved scikit-learn pipeline is loaded by the application.

## Member contributions
Replace this section with the actual names and verified task allocation of all group members. Do not invent contributions. Suggested work areas: dataset/EDA; preprocessing and model experiments; evaluation and interpretation; Flask interface and validation; testing, report, and presentation. Ensure the percentages total 100% and reflect actual work.
