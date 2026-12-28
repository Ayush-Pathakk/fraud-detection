# Fraud Detection with Cost-Sensitive Decisioning

A CPU-based fraud detection pipeline comparing logistic regression and random forest. It calibrates probabilities, optimizes APPROVE / REVIEW / BLOCK thresholds under configurable costs, and serves predictions with optional SHAP explanations through FastAPI.

## Run locally (Python 3.11)

Windows PowerShell:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.train --data-source synthetic --quick
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
~~~

Open [Swagger UI](http://localhost:8000/docs) to inspect and call /predict. /health and /model-info report service readiness and the trained model.

For real-data training, download [ULB/Worldline Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into data/creditcard.csv and run:

~~~powershell
.\.venv\Scripts\python.exe -m src.train --data-source real
~~~

The raw dataset and trained models are excluded from Git. Synthetic mode is for testing only; its results must not be presented as real-data performance. Training regenerates local artifacts and reports.

## Method

- Deduplicate transactions, then stratify into 60/20/20 train, validation and test splits. Fit preprocessing and cross-fitted calibration on training data only.
- Compare logistic regression and random forest against a dummy baseline using PR-AUC as the primary metric. Select models and decision thresholds on validation; report final performance on test.
- Optimize an illustrative cost model with missed fraud, false blocks, review expense and review effectiveness. Explain the uncalibrated base model using SHAP.

## Saved evaluation

The included [evaluation report](reports/evaluation_report.md) records a run on the real dataset: 283,726 cleaned transactions, 473 frauds, and 95 frauds in the test split.

| Selected model (test) | PR-AUC | ROC-AUC | Recall at 1% FPR |
| --- | ---: | ---: | ---: |
| Random forest + isotonic calibration | 0.8101 | 0.9554 | 0.8526 |

Under the report's illustrative assumptions, the three-way policy's estimated test cost was 9,450 versus 13,150 for a calibrated 0.5 binary threshold. These are modeled costs, not actual savings. Scores are from the saved report, not a newly rerun benchmark.

## Structure

- src/ — loading, preprocessing, training, calibration, evaluation and cost optimization
- app/ — prediction and explanation API
- tests/ — data, model and API checks
- notebooks/ — exploratory analysis
- reports/ — aggregate results and plots

## Docker

Train locally first, then build and run the image:

~~~bash
docker build -t fraud-detection .
docker run -p 8000:8000 fraud-detection
~~~

## Limitations

Static offline dataset; one validation split with few frauds; illustrative costs; anonymized PCA features; publisher-side PCA used all rows. No production, drift or latency evaluation is claimed.
