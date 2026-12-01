from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest
from inventory import evaluate

ROOT = Path(__file__).resolve().parents[1]

def test_example_dataset():
    data = pd.read_csv(ROOT / "supply_chain_data.csv")
    result = evaluate(data)
    assert len(result.train_skus) == 80
    assert len(result.test_skus) == 20

def test_dashboard_smoke():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Sales estimation").run()
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
