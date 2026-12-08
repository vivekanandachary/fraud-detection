# Fraud Detection

A banking fraud detection demo that scores transactions and explains each decision.

live demo: https://gmmqoyyjfjs7vbcdnr6eke.streamlit.app/
## Features
- Compares Logistic Regression, Random Forest and XGBoost
- Handles imbalanced data with class weights
- Chooses the decision threshold based on cost
- Explains predictions (SHAP values for Logistic Regression and XGBoost; typical-value comparison for Random Forest)
- Streamlit dashboard

## Run
```bash
pip install -r requirements.txt
python train.py          # train and print results
streamlit run app.py     # open the dashboard (trains its own copy on first load)
```

## Files
| File | Purpose |
|---|---|
| `train.py` | Data generation, training, evaluation, explanations |
| `app.py` | Streamlit dashboard |
| `requirements.txt` | Dependencies |

## Results
Test set of 20,000 synthetic transactions (about 1% fraud). XGBoost was not installed for this run.

Model selected: Logistic Regression.

| Metric | Target | Result |
|---|---|---|
| Fraud recall | > 80% | 95.7% |
| False positive rate | < 5% | 0.88% |
| Precision | - | 50.7% |
| PR-AUC | - | 0.942 |

**The data is synthetic, so these results do not reflect real-world performance.**

## Future work
Real data, hyperparameter tuning, a REST API, drift monitoring and cloud deployment.
