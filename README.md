# Predicting Diabetes from the 2024 BRFSS Survey

Supervised classification of diabetes status on the CDC's 2024 Behavioral Risk Factor
Surveillance System (BRFSS) survey, plus a look at which predictors are new in the 2024 data.
Midterm project for CS 6140 Machine Learning, Northeastern University, Fall 2025 (individual project).

- Notebook: [`diabetes_prediction.ipynb`](diabetes_prediction.ipynb)
- Report (7 pages, IEEE format): [`report/Diabetes_Prediction_Report.pdf`](report/Diabetes_Prediction_Report.pdf)

## Data
- 2024 BRFSS: 457,670 survey records and 301 variables, from all 50 U.S. states.
- Target: `DIABETE4`, converted to binary. "Yes" counts as diabetic. "No", "pre-diabetes or
  borderline" and "only during pregnancy" count as non-diabetic. "Don't know" and "Refused" are dropped.
- The raw file (`LLCP2024.XPT`, about 1 GB) is not in this repo. Download the 2024 SAS transport
  file from the CDC BRFSS annual data page (https://www.cdc.gov/brfss/annual_data/annual_2024.html).
- [`data/BRFSS_2024_variables.md`](data/BRFSS_2024_variables.md) lists what each variable means.

## Method
1. **Cleaning.** Dropped columns with more than 10% missing values and survey-administration
   columns, then dropped rows that still had gaps. Removed "don't know", "refused" and "not asked"
   answers.
2. **Feature selection.** Built a Pearson correlation heatmap over the remaining 111 variables and
   removed redundant disability and chronic-condition variables. That left 37 predictors.
3. **Class balance.** The data is about 9:1 non-diabetic to diabetic. Random undersampling of the
   majority class without replacement gave a balanced set of 29,514 rows.
4. **Models.** Logistic Regression, K-Nearest Neighbors and Random Forest (scikit-learn), each
   trained on an 80/20 split with z-score scaling in three setups: imbalanced data, balanced data,
   and balanced data with tuning.
5. **Tuning.** `GridSearchCV` with 10-fold cross-validation on accuracy.

## Results (tuned models, balanced data, held-out test set)

| Model | Accuracy | Recall (diabetic) | F1 (diabetic) | AUC |
|---|---|---|---|---|
| Random Forest | 0.774 | 0.818 | 0.783 | 0.847 |
| Logistic Regression | 0.769 | 0.779 | 0.771 | 0.847 |
| K-Nearest Neighbors | 0.745 | 0.756 | 0.748 | 0.818 |

On the imbalanced data, every model scored 0.90 accuracy but recalled only 8-16% of diabetic
respondents. Balancing the classes is what made the models useful.

**Top predictors** in both tuned models: age group, self-reported general health and BMI. Regular
checkups and vaccinations also ranked high. Pneumonia vaccination was a strong predictor that
earlier BRFSS studies rarely mention. The 2024 survey adds dental-visit and tooth-removal
variables (`RMVTETH4`), which carry some signal. It also no longer includes cholesterol and high
blood pressure, which earlier studies found to be strong predictors.

## Running it
The notebook was written in Google Colab and reads the data from Google Drive. To run it locally:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook diabetes_prediction.ipynb
```

Then skip the `drive.mount` cell and point `pd.read_sas(...)` at your local copy of `LLCP2024.XPT`.
The saved outputs in the notebook come from the original Colab run.
