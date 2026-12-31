# Telco Customer Churn Prediction

This Streamlit application estimates the probability that a telecom customer will leave. Enter a customer’s service history, contract and billing details to see a churn probability, a predicted class and a risk band.

**On a test set of 1,409 customers, logistic regression identified 209 of the 374 customers who left.** It achieved 80.55% accuracy and a ROC-AUC of 0.8420. Its recall of 55.88% highlights a practical limitation: nearly half of the customers who left were missed at the default threshold.

## Application preview

![Example prediction showing a churn probability of 37.73%](reports/app_prediction.png)

<details>
<summary>View the customer input form</summary>

![Customer profile and service selections](reports/app_home.png)

</details>

The app displays low risk below 40%, medium risk from 40% to below 70%, and high risk from 70% onward. These illustrative bands are separate from the classifier’s default decision threshold of 50%.

## Run the app on Windows

Use Python 3.12 and open PowerShell in the folder containing `app.py`. If the project already has a working virtual environment, skip the first command.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal, usually [http://localhost:8501](http://localhost:8501). The app loads the fitted preprocessing and classification pipeline from `models/churn_model.pkl`. Only load model files from a trusted source.

## Reproduce the analysis

Download [IBM’s Telco Customer Churn CSV](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) and save it as `data/Telco-Customer-Churn.csv`. The CSV is needed to rerun the notebooks. The app can run with the saved model alone.

Run the notebooks in order with the working directory set to `notebooks/`.

1. [Explore the data](notebooks/01_data_exploration.ipynb) — inspect 7,043 customer records, class balance and churn by contract type.
2. [Clean billing records](notebooks/02_data_cleaning.ipynb) — check customer IDs and convert total charges to numbers. All 11 blank totals belonged to zero-tenure accounts, for which the analysis assumes no charges had accumulated.
3. [Prepare features and compare models](notebooks/03_feature_engineering.ipynb) — split the data, fit preprocessing pipelines, evaluate classifiers and verify that the saved model reproduces the original probabilities.

The third notebook uses the selected hyperparameters by default. Set `RUN_FULL_SEARCH = True` to repeat the full grid searches.

## Experimental design

- **Target:** `Churn`, with Yes encoded as 1. The customer ID is excluded from the predictors.
- **Split:** 5,634 training customers and 1,409 test customers, stratified by churn with random seed 42.
- **Preprocessing:** standardize three numeric fields, one-hot encode 15 categorical fields and retain the binary senior citizen indicator. These steps produce 45 features from 19 inputs.
- **Tuning:** compare 54 decision tree configurations and 48 random forest configurations using stratified five-fold cross-validation on the training set. Each fold fits its own preprocessing. Accuracy determines the winning configuration.

## Test results

Precision, recall and F1 refer to the churn class.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 80.55% | 65.72% | 55.88% | 60.40% | 0.8420 |
| Decision tree | 79.21% | 65.76% | 45.19% | 53.57% | 0.8297 |
| Random forest | 80.06% | 65.76% | 51.87% | 58.00% | 0.8404 |

![Comparison of model performance](reports/model_comparison.png)

![ROC curves for all three classifiers](reports/roc_comparison.png)

[Model metrics CSV](reports/model_comparison.csv) · [Decision tree depth experiment](reports/decision_tree_depth_results.csv)

## Model choice and limitations

The unrestricted decision tree scored 99.80% on training data and 72.82% on test data. With a maximum depth of 4 and at least 10 samples per leaf, the tuned tree scored 79.61% and 79.21%, respectively.

Logistic regression and the tuned forest had similar ROC-AUC scores. Logistic regression achieved the highest observed recall and F1 and was straightforward to deploy, so it powers the app.

| Actual outcome | Predicted stay | Predicted churn |
|---|---:|---:|
| Stayed | 926 | 109 |
| Left | 165 | 209 |

A retention team would need to weigh the cost of missing 165 customers against contacting 109 customers who stayed. The test split also informed the choice of model. A fresh sample would be needed to independently assess performance on future customers.
