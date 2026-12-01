# Supply Chain Analytics & Inventory Decision Support

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

An exploratory machine learning dashboard for supply chain data analysis, inventory decision support and segmentation. This is a prototype, not a validated production forecasting system.

## Technical overview

| Module | Implementation |
| --- | --- |
| Data ingestion | CSV upload and pandas DataFrame preview |
| Data preparation | Label encoding and missing-value removal |
| Regression | Linear Regression, Random Forest and Gradient Boosting |
| Model comparison | Mean squared error on an 80/20 split |
| Segmentation | StandardScaler and K-Means (3 clusters) |
| Neural network experiment | Keras dense network with 64 and 32 hidden units |
| Dashboard | Streamlit, Matplotlib and Seaborn |

```mermaid
flowchart TD
    A[CSV upload] --> B[Data cleaning]
    B --> C[Regression comparison]
    B --> D[Segmentation]
    C --> E[Inventory heuristic]
    D --> F[Segment visualizations]
```

## Repository structure

```text
Supply-chain-Management/
  app.py                  # Streamlit application
  requirements.txt        # Python dependencies
  supply_chain_data.csv   # Example data
  .devcontainer/          # Development environment configuration
```

## Getting started

Run from the repository root:

```bash
git clone https://github.com/lavkushy145/Supply-chain-Management.git
cd Supply-chain-Management
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, activate with `.venv\Scripts\activate`. Dependency compatibility is not yet pinned or independently validated; TensorFlow support depends on the Python version and platform.

Upload the included CSV, open Data Cleaning, remove missing values, then select Inventory Optimization or Customer Segmentation.

## Evaluation and known limitations

- **Target leakage:** the current inventory regression uses `Number of products sold` as both a feature and target. The ANN experiment also includes the target in its inputs. Current regression scores must not be interpreted as valid predictive performance.
- Preprocessing is performed before the train/test split. Future supervised pipelines should fit preprocessing on training data only.
- The selected model is chosen using test-set MSE; model selection should use validation data and a separate final test set.
- The reorder recommendation is a heuristic (predicted sales multiplied by 1.1), not a validated inventory optimization policy.
- Clustering uses encoded product and demographic categories; encoding choices and cluster stability require validation. Rows should not automatically be interpreted as unique customers.
- No independently reproduced model scores or production deployment are claimed.

## Engineering roadmap

- [ ] Remove target leakage and establish a naive baseline.
- [ ] Introduce train-only preprocessing and a reproducible evaluation protocol.
- [ ] Validate the input schema, categorical encodings and missing values.
- [ ] Add dependency constraints, automated tests and CI.
- [ ] Verify dataset provenance and usage rights before redistribution.

## Intended use

Educational and exploratory analytics. Do not use the current model to make operational inventory or customer-targeting decisions without independent validation.
