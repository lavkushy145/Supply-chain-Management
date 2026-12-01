# Supply Chain Analytics | Reproducible ML Engineering

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-F7931E?logo=scikitlearn&logoColor=white)

A cross-sectional sales estimation and exploratory product segmentation prototype, with explicit data validation, training-only preprocessing, model selection and held-out evaluation.

## Architecture

```mermaid
flowchart TD
  A[CSV data] --> B[Schema and SKU validation]
  B --> C[80/20 split]
  C --> D[Training partition]
  C --> E[Independent holdout]
  D --> F[Five-fold CV with preprocessing per fold]
  F --> G[Select by CV MAE and refit]
  G --> H[Holdout MAE RMSE R2]
  E --> H
  A --> I[Exploratory product clustering]
```

## Evaluation protocol

| Component | Implementation |
| --- | --- |
| Target | Number of products sold |
| Predictors | Product type, Price |
| Excluded | Sales target, revenue, SKU identifier, demographics and other potentially contemporaneous features |
| Split | 80/20 random split, seed 42, unique SKUs required |
| Model selection | Five-fold training-only CV, minimum MAE |
| Candidates | Median baseline, Ridge, Random Forest |
| Preprocessing | StandardScaler and OneHotEncoder inside the pipeline |
| Final evaluation | Holdout MAE, RMSE and R² for selected model and median baseline |

The included CSV has 100 records and 100 distinct SKUs. The dataset has no time index. Therefore this experiment does not establish future forecasting accuracy or causal effects of price. No performance improvement is assumed; the median baseline may win. Dataset provenance and rights must be verified before redistribution or operational use.

## Quick start

Python 3.11 is the proposed CI environment. Dependency versions are explicit; transitive dependencies are not fully locked.

```bash
git clone https://github.com/lavkushy145/Supply-chain-Management.git
cd Supply-chain-Management
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m streamlit run app.py
```

Windows activation: `.venv\Scripts\activate`. The application loads the included CSV by default or accepts an uploaded CSV.

## Repository layout

- `inventory.py`: schema validation, pipelines, model selection and evaluation.
- `app.py`: Streamlit interface and descriptive product segmentation.
- `tests/test_inventory.py`: leakage isolation, schema checks, preprocessing and unknown-category tests.
- `requirements.txt`, `requirements-dev.txt`: explicit direct dependencies.
- `supply_chain_data.csv`: existing example dataset.

## Responsible interpretation

The previous implementation used the sales target as a predictor and selected models on test scores. The revised implementation excludes the target and downstream features, fits preprocessing within each training fold and selects using CV rather than holdout metrics. The prior ANN experiment and unvalidated reorder heuristic are removed. Segmentation now describes product records rather than demographic customer targeting.

No model scores are hardcoded. Results are calculated when the user runs evaluation. Before operational deployment, acquire time-stamped data and evaluate on temporal holdouts, verify predictor availability at decision time, and validate an inventory policy using service levels, costs and lead times.
