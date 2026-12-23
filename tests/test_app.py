from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import train
from tests.test_train import sample_data

APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture()
def trained_model(tmp_path):
    model, _ = train.train(sample_data(), test_size=0.25)
    return train.save(model, tmp_path / "model.pkl")


def test_page_predicts_with_a_trained_model(trained_model, monkeypatch):
    monkeypatch.setenv("CHURN_MODEL", str(trained_model))
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    app.number_input[0].set_value(35)
    app.number_input[1].set_value(12)
    app.number_input[2].set_value(80.0)
    app.number_input[3].set_value(300)
    app.button[0].click().run()
    assert not app.exception
    text = " ".join(item.value for item in app.markdown)
    assert "Prediction:" in text


def test_page_explains_what_to_run_when_the_model_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_MODEL", str(tmp_path / "absent.pkl"))
    app = AppTest.from_file(str(APP)).run()
    assert len(app.error) == 1
    assert "python train.py" in app.error[0].value
