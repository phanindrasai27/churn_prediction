# churn_prediction

A churn-prediction demo in two parts: `train.py` fits a scikit-learn pipeline
on `customer_churn_large_dataset.xlsx` and writes the model, and `app.py` is a
Streamlit page that loads that model and predicts from six inputs.

## Requirements

- Python 3.10

## Setup

```bash
pip install -r requirements.txt
python train.py          # about 10 seconds, writes random_forest_model.pkl
streamlit run app.py
```

Streamlit prints a local address (by default http://localhost:8501). Fill in
age, subscription length, monthly bill, usage, gender and location, then press
**Predict**.

`random_forest_model.pkl` is a build artefact: it is not committed and
`.gitignore` keeps it out. Run `train.py` first, or the page tells you to.

## What the model is worth

`train.py` prints the held-out scores. On the committed dataset they come out
at about **0.50 accuracy and 0.50 ROC AUC**, which is chance: the labels in
this synthetic dataset look unrelated to the six features. The pipeline, the
artefact and the page work end to end; the model is not a usable churn
predictor, and nothing here claims otherwise.

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

Five tests: training returns a model that predicts from raw columns, the pickle
round-trips, an unseen location does not crash the pipeline, the page predicts
with a trained model, and the page explains what to run when the model file is
missing. They train on synthetic rows, so no pickle and no network are needed.
CI runs the same command on Python 3.11 for pushes to `main` and for pull
requests.

## Files

- `train.py` - loads the dataset, fits the preprocessing pipeline plus a random
  forest, reports held-out accuracy and ROC AUC, writes the pickle
- `app.py` - the Streamlit page
- `model_building.ipynb` - the original exploration notebook
- `customer_churn_large_dataset.xlsx` - the dataset; see `NOTICE`
- `Documentation.docx` - the write-up that came with it

## License

MIT for the code. See `LICENSE`. The dataset and the document are third-party
and are not covered: see `NOTICE`.
