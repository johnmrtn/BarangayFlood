# BarangayFlood: A Machine Learning-Based Barangay Flood Risk Classification Web Application

## Abstract
This project develops a Flask-based prototype that classifies records into Low, Moderate, High, or Severe flood-risk categories using the instructor-provided synthetic Barangay Flood Risk dataset. Three supervised classification algorithms—Decision Tree, Random Forest, and K-Nearest Neighbors—were tuned and compared. The selected model was **Random Forest**, chosen using the highest mean 5-fold stratified cross-validation macro-F1. On a held-out test set of 360 records, it achieved accuracy **0.642**, macro precision **0.599**, macro recall **0.581**, macro-F1 **0.589**, and macro ROC-AUC (one-vs-rest) **0.846**. The application displays predicted class probabilities and model information. Since the dataset is synthetic, the prototype is for educational use only and must not be used for real disaster decisions.

## 1. Introduction
Flood risk classification is a multiclass supervised learning problem when the outcome is one of several ordered categories. This project demonstrates an end-to-end machine-learning workflow using a course-provided dataset. The target users are students and instructors evaluating a practical ML application. The system predicts the dataset label from the environmental and community indicators supplied by a user.

## 2. Methodology

### 2.1 Dataset
The supplied CSV contains 1,800 records and 13 columns. The target variable is `flood_risk_level`; `barangay_id` is excluded because it is an identifier. Predictors include elevation, distance to river/coast, 24-hour rainfall, drainage condition, impervious surface ratio, soil type, population density, slope, high tide during rain, and past flood events over five years. The class distribution is:
- Low: 810
- Moderate: 540
- High: 306
- Severe: 144
Missing values in the supplied file: 0.

### 2.2 Exploratory data analysis
The notebook generates class distribution, numerical distributions, correlation heatmap, boxplots by risk level, and rainfall-by-class visualizations. Interpretations should be reviewed against the generated plots before the final oral presentation. The class distribution is imbalanced, so macro-averaged metrics are emphasized.

### 2.3 Preprocessing and feature handling
The identifier `barangay_id` is removed from predictors. Numeric columns use median imputation and standardization. Categorical columns use most-frequent imputation and one-hot encoding with unknown categories ignored. These transformations are inside the scikit-learn pipeline so they are fitted only on training folds, reducing data leakage.

### 2.4 Data splitting and validation
The data are divided into 80% training and 20% held-out test data using stratification and random_state=42. Five-fold StratifiedKFold cross-validation with shuffling and random_state=42 is used for hyperparameter selection on the training partition only. The held-out test partition is not used for tuning.

### 2.5 Algorithms and tuning
The baseline is a Decision Tree. Random Forest and K-Nearest Neighbors provide alternative model families. GridSearchCV optimizes macro-F1. Exact best parameters are saved in `metrics.json` and reproduced in the notebook.

### 2.6 Evaluation
The required classification metrics are reported on the held-out test set. Confusion matrices and per-class precision, recall, and F1 are included in `metrics.json` and the notebook. Multiclass ROC-AUC is macro one-vs-rest. Macro metrics give each class equal weight, which is useful when class counts differ.

## 3. Results and Discussion

### 3.1 Model comparison
| Model | CV macro-F1 | Test accuracy | Test macro-F1 | Macro ROC-AUC (OVR) |
|---|---:|---:|---:|---:|
| Decision Tree | 0.451 | 0.481 | 0.411 | 0.659 |
| Random Forest | 0.550 | 0.642 | 0.589 | 0.846 |
| K-Nearest Neighbors | 0.517 | 0.589 | 0.488 | 0.810 |

The final model was selected by training cross-validation macro-F1, not by selecting the best-looking test score. Selected model: **Random Forest**. Its held-out test results were accuracy **0.642**, macro precision **0.599**, macro recall **0.581**, macro-F1 **0.589**, and macro ROC-AUC **0.846**.

### 3.2 Per-class performance
| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| High | 0.525 | 0.508 | 0.517 | 61 |
| Low | 0.761 | 0.827 | 0.793 | 162 |
| Moderate | 0.510 | 0.472 | 0.490 | 108 |
| Severe | 0.600 | 0.517 | 0.556 | 29 |

### 3.3 Interpretability
Permutation importance on the held-out test data identifies which original input columns most affect macro-F1 when shuffled. The leading features are:
- rainfall_24h_mm: 0.1869 mean importance
- drainage_condition: 0.1417 mean importance
- elevation_m: 0.1046 mean importance
- dist_to_river_m: 0.0803 mean importance
- soil_type: 0.0662 mean importance
- past_flood_events_5yr: 0.0481 mean importance
These values describe model reliance in this dataset; they do not establish causal relationships.

### 3.4 Application
The Flask application contains a validated input form, a plain-language predicted category, class probabilities, and an About the Model page showing dataset source, algorithm, comparison, and test performance. Invalid or out-of-range values are rejected with a friendly message.

## 4. Conclusion and Recommendations
The project demonstrates a reproducible multiclass classification pipeline and a web interface for interacting with the saved model. The selected model was determined using 5-fold stratified cross-validation macro-F1 and evaluated on a held-out test set. Future work should use independently collected, quality-checked, geographically representative observations and external validation before any real-world use. A real deployment would also require domain-expert review, uncertainty communication, monitoring, data governance, and coordination with official disaster-risk authorities.

## Ethical, fairness, and privacy considerations
The course dataset is synthetic and does not represent verified barangay measurements. Its labels and relationships may not reflect actual local conditions. Predictions could be misunderstood as official warnings; the interface therefore states its educational limitation. Any future real dataset should be collected with appropriate permissions, data minimization, security controls, and compliance with applicable privacy requirements. Model performance should be assessed across geographic and community subgroups before use.

## References
Iloilo Science and Technology University course instructor. (2026). *S3 Barangay Flood Risk dataset* [Synthetic dataset provided for the course].
scikit-learn developers. (n.d.). *scikit-learn: Machine learning in Python*. https://scikit-learn.org/
Flask. (n.d.). *Flask documentation*. https://flask.palletsprojects.com/
