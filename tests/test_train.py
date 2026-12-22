import pickle

import pandas as pd

import train


def sample_data(rows=200):
    locations = ["Houston", "New York", "Miami", "Chicago"]
    return pd.DataFrame({
        "Age": [20 + (i % 40) for i in range(rows)],
        "Gender": ["Male" if i % 2 else "Female" for i in range(rows)],
        "Location": [locations[i % 4] for i in range(rows)],
        "Subscription_Length_Months": [1 + (i % 24) for i in range(rows)],
        "Monthly_Bill": [10.0 + (i % 90) for i in range(rows)],
        "Total_Usage_GB": [50 + (i % 400) for i in range(rows)],
        "Churn": [i % 2 for i in range(rows)],
    })


def test_train_returns_a_model_that_predicts_from_raw_columns():
    model, scores = train.train(sample_data(), test_size=0.25)
    assert 0.0 <= scores["accuracy"] <= 1.0
    assert scores["train_rows"] + scores["test_rows"] == 200
    frame = sample_data(4)[train.NUMERIC_FEATURES + train.CATEGORICAL_FEATURES]
    predictions = model.predict(frame)
    assert len(predictions) == 4
    assert set(predictions) <= {0, 1}


def test_save_writes_a_pickle_that_loads_and_predicts(tmp_path):
    model, _ = train.train(sample_data(), test_size=0.25)
    path = train.save(model, tmp_path / "model.pkl")
    with open(path, "rb") as handle:
        loaded = pickle.load(handle)
    frame = sample_data(3)[train.NUMERIC_FEATURES + train.CATEGORICAL_FEATURES]
    assert list(loaded.predict(frame)) == list(model.predict(frame))


def test_an_unseen_location_does_not_crash_the_pipeline():
    model, _ = train.train(sample_data(), test_size=0.25)
    frame = pd.DataFrame({"Age": [30], "Gender": ["Female"], "Location": ["Atlantis"],
                          "Subscription_Length_Months": [5], "Monthly_Bill": [50.0],
                          "Total_Usage_GB": [100]})
    assert len(model.predict(frame)) == 1
