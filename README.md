# MachineLearning-2026.2

Final project for the Machine Learning course (2026.2), Internet Systems program. Instructor: Anthony Lins.
Track 3: Mobility and subscriptions.

| Task           | Dataset                         | Target          | Notebook                            |
|----------------|---------------------------------|-----------------|-------------------------------------|
| Regression     | Bike Sharing, hourly (UCI #275) | `total_rentals` | `notebooks/01_regression.ipynb`     |
| Classification | Telco Customer Churn (IBM)      | `Churn`         | `notebooks/02_classification.ipynb` |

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

## Authors

- André Luís Gomes da Silva Filho
- Arthur Azevedo Costa de Paula
- Dayvson da Conceição de Moura
- Hallason Matias da Silva
- Vinícius de Almeida Silva
