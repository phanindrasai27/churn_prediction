# Contributing

A churn-prediction demo: a training script that fits a scikit-learn pipeline,
and a Streamlit page that loads the fitted model and predicts from six inputs.
Bug reports and small, focused pull requests are welcome.

## Getting set up

1. Fork the repository and clone your fork.
2. Install the dependencies:

   ```bash
   pip install -r requirements.txt -r requirements-dev.txt
   ```

3. Train the model. This reads `customer_churn_large_dataset.xlsx`, takes about
   ten seconds, and writes `random_forest_model.pkl`:

   ```bash
   python train.py
   ```

   The pickle is a build artefact and is not committed; `.gitignore` keeps it
   out.

4. Run the page:

   ```bash
   streamlit run app.py
   ```

5. Run the tests:

   ```bash
   python -m pytest -q
   ```

   The tests train a small model on synthetic rows, so they need no pickle on
   disk and no network.

## What a pull request should contain

- One change, described in the pull request body: what it changes and why.
- A test for any change to `train.py` or to the page's prediction path.
- The tests passing locally. CI runs the same command on Python 3.10.
- No committed pickle or other build output.

## Review

This is a personal project, so review happens when time allows. There is no
guaranteed turnaround.

## A note on the data

The committed dataset's labels look unrelated to its features: the training
script reports accuracy near 0.5 and ROC AUC near 0.5 on held-out rows. The
pipeline and the page work; the model is not a usable churn predictor, and
`train.py` prints the measured numbers so that stays visible.
