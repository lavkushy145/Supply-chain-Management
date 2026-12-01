import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from inventory import FEATURES, TARGET, SEED, evaluate, validate_data

@pytest.fixture
def sample():
    rng = np.random.default_rng(42)
    n = 40
    prices = rng.uniform(1, 100, n)
    return pd.DataFrame({
        "SKU": [f"SKU{i}" for i in range(n)],
        "Product type": ["A", "B"] * (n // 2),
        "Price": prices,
        TARGET: 100 + 2 * prices + rng.normal(0, 2, n),
        "Revenue generated": rng.uniform(10, 1000, n),
    })

def test_target_and_outcome_features_excluded():
    assert FEATURES == ["Product type", "Price"]
    assert TARGET not in FEATURES
    assert "Revenue generated" not in FEATURES

def test_holdout_and_metrics(sample):
    result = evaluate(sample)
    assert not set(result.train_skus) & set(result.test_skus)
    assert len(result.train_skus) == 32
    assert len(result.test_skus) == 8
    assert result.selected_model == min(result.cv_mae, key=result.cv_mae.get)
    assert all(np.isfinite(v) for v in result.test_metrics.values())

def test_holdout_changes_do_not_affect_training(sample):
    original = evaluate(sample)
    modified = sample.copy()
    mask = modified["SKU"].isin(original.test_skus)
    modified.loc[mask, TARGET] += 10000
    modified.loc[mask, "Price"] += 10000
    modified.loc[mask, "Product type"] = "never-seen-category"
    replay = evaluate(modified)
    assert original.selected_model == replay.selected_model
    assert original.cv_mae == replay.cv_mae
    np.testing.assert_allclose(
        original.model.predict(sample[FEATURES]),
        replay.model.predict(sample[FEATURES])
    )

def test_preprocessor_fitted_on_training_only(sample):
    result = evaluate(sample)
    train, _ = train_test_split(validate_data(sample), test_size=0.2, random_state=SEED)
    scaler = result.model.named_steps["preprocess"].named_transformers_["numeric"]
    np.testing.assert_allclose(scaler.mean_, [train["Price"].mean()])

def test_unknown_category(sample):
    result = evaluate(sample)
    unseen = pd.DataFrame({"Product type": ["C"], "Price": [12.0]})
    assert np.isfinite(result.model.predict(unseen)).all()

@pytest.mark.parametrize("problem", ["missing", "duplicate", "negative", "nan", "small"])
def test_validation(sample, problem):
    if problem == "missing":
        sample = sample.drop(columns=[TARGET])
    elif problem == "duplicate":
        sample.loc[1, "SKU"] = sample.loc[0, "SKU"]
    elif problem == "negative":
        sample.loc[0, "Price"] = -1
    elif problem == "nan":
        sample.loc[0, TARGET] = np.nan
    else:
        sample = sample.head(10)
    with pytest.raises(ValueError):
        validate_data(sample)
