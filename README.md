# MachineLearning-2026.2

Final project for the Machine Learning course (2026.2), Internet Systems program. Instructor: Anthony Lins.
Track 3: Mobility and subscriptions.

| Task           | Dataset                         | Target          | Notebook                            | Google Colab |
|----------------|---------------------------------|-----------------|-------------------------------------|--------------|
| Regression     | Bike Sharing, hourly (UCI #275) | `total_rentals` | `notebooks/01_regression.ipynb`     | [Open](https://colab.research.google.com/drive/1RldXQqoiYQ3KxD3lOyAnV3PB-AvIt0Pa?usp=sharing) |
| Classification | Telco Customer Churn (IBM)      | `Churn`         | `notebooks/02_classification.ipynb` | [Open](https://colab.research.google.com/drive/1-bpsG4oW_zJDqyoYZi3M6Ommr6VshX6c?usp=sharing) |

Dataset sources: [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), [Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d).

## Problems

**Regression.** A bike sharing operator needs to know how many bikes will be in use at each hour to decide how many to keep at the stations and when to rebalance or service them. Business question: how many bikes will be rented in a given hour, given the calendar and weather conditions? The data has 17,379 hourly records from the Capital Bikeshare system in Washington, D.C., covering 2011 and 2012, and the result is reported in bikes per hour.

**Classification.** Business question: which customers are most likely to cancel the service, so that the retention team can act before the cancellation?

## Notebook sections

Both notebooks follow the same order.

1. Setup: imports, constants and seed.
2. ETL: download, type fixes, standardized names, removal of leaking columns, cleaned data and data dictionary. Only transformations that do not learn from the data.
3. EDA and hypothesis tests: profile, distributions, relation to the target, Pearson and Spearman correlations and at least three hypothesis tests.
4. Data quality: log of each problem found, the decision taken and its impact.
5. Modeling: test split before any transformation, preprocessing inside a `Pipeline`, baseline and at least three models with cross validation.
6. Evaluation and statistics: test-set metrics, bootstrap confidence intervals and a paired comparison of the two best models.
7. Interpretation, limitations and recommendations: coefficients, permutation importance, worst predictions and conclusions in business terms.

## Setup

```bash
pip install -r requirements.txt
```

Dependency versions are pinned in `requirements.txt`. Notebooks run end to end on Google Colab (Runtime > Run all).

## Structure

```text
├── datas/
│   ├── raw/          original datasets, unmodified, one folder per dataset
│   └── processed/    cleaned datasets, data dictionaries, quality logs, one folder per dataset
├── notebooks/        regression and classification
├── reports/          report, AI usage log, slides
└── requirements.txt
```

## Conventions

- Random seed: 42.
- Train/test split precedes any fitted transformation.
- Preprocessing and resampling run inside `Pipeline` objects.
- AI usage is logged in `reports/ai_usage_log.json`, where each entry has the scope `shared`, `regression` or `classification`.

## Streamlit application

The Streamlit application exposes the two final pipelines without retraining them on each request:

Public application: [unicap-ap-maq.streamlit.app](https://unicap-ap-maq.streamlit.app/)

- churn probability and retention prioritization using the threshold selected on out-of-fold training predictions;
- a historical Bike Sharing demand simulator restricted to Washington, D.C., in 2011 and 2012.

Generate the fitted artifacts from the repository root:

```bash
python scripts/export_models.py
```

The command creates the two fitted pipelines and their metadata in `artifacts/`. Start the application with:

```bash
streamlit run streamlit_app.py
```

The application is an academic demonstration. It must not receive real customer data or make automatic decisions about prices, benefits, service restrictions or customer treatment.

## Streamlit Community Cloud

The deployment uses `streamlit_app.py` as its entrypoint and requires Python 3.14, matching the runtime used to serialize the model artifacts. In Streamlit Community Cloud:

1. connect this GitHub repository;
2. select the `main` branch;
3. select `streamlit_app.py` as the main file;
4. open Advanced settings and select Python 3.14;
5. deploy and validate both prediction pages.

The repository includes the serialized artifacts because the deployed application does not train models during startup. Dependency versions are pinned in `requirements.txt` to keep the serialized pipelines compatible with the hosting environment.

## Authors

- André Luís Gomes da Silva Filho
- Arthur Azevedo Costa de Paula
- Dayvson da Conceição de Moura
- Hallason Matias da Silva
- Vinícius de Almeida Silva
