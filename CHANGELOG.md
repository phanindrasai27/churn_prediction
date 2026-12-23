# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `train.py`: trains the model from the dataset in the repository and writes
  `random_forest_model.pkl`, which `app.py` loads. Before this, the app
  depended on a pickle that was never committed, so a clean clone could not
  run.
- Tests for training, saving and loading the model, and for the page, run by CI
  on pushes to `main` and on pull requests.
- `requirements.txt` and `requirements-dev.txt` with the versions the code was
  run against.
- Contributor guide, issue template, pull request template and this changelog.
- Weekly dependency update pull requests for pip and GitHub Actions.

### Fixed

- `app.py` one-hot encoded `Gender` and `Location` itself and then called the
  pickled model, which does its own preprocessing through a pipeline. That
  would have failed at prediction time. The page now passes the raw columns to
  the pipeline.
- `app.py` imported `xgboost` without using it, and crashed at import when the
  pickle was missing. It now shows what to run instead.
- The Location selector offered four cities while the dataset contains six.
