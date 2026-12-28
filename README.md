# Fraud Detection

Detect potentially fraudulent credit card transactions using logistic regression and random forest. Instead of a single classification threshold, the model chooses APPROVE, REVIEW or BLOCK based on the estimated cost of each decision.

## Setup

Python 3.11, Windows PowerShell:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.train --data-source synthetic --quick
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
~~~

Try the prediction API at [localhost:8000/docs](http://localhost:8000/docs).

For real-data training, download the [credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) to data/creditcard.csv, then run:

~~~powershell
.\.venv\Scripts\python.exe -m src.train --data-source real
~~~

The dataset and trained models are not committed. Synthetic data is for testing the pipeline, not measuring real-world fraud performance.

## How it works

1. Clean the data and create stratified train/validation/test splits.
2. Train the models, calibrate probabilities and compare using PR-AUC.
3. Choose the decision thresholds on validation data using an illustrative cost model.
4. Serve predictions and optional SHAP explanations through FastAPI.

## Results

The [saved real-data report](reports/evaluation_report.md) records 283,726 cleaned transactions and 473 frauds. The selected random forest with isotonic calibration achieved test PR-AUC **0.8101**, ROC-AUC **0.9554**, and recall **0.8526 at 1% FPR**. Estimated test cost was 9,450 for the three-way policy versus 13,150 for a calibrated 0.5 binary threshold, using modeled costs rather than actual savings.

These are results from the saved run. The model uses offline data, anonymized features and one validation split; it has not been evaluated in production.

## Project folders

- src/ - data, training and evaluation
- app/ - FastAPI prediction API
- notebooks/ - exploratory analysis
- reports/ - saved evaluation results
- tests/ - automated tests

Run tests with:

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
~~~

Optional: after training, build the Docker image and run it.

~~~bash
docker build -t fraud-detection .
docker run -p 8000:8000 fraud-detection
~~~
