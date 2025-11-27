# Simple ML Example (Iris) — Low to Medium

This repository contains a small, self-contained Python example that trains a Random Forest classifier on the Iris dataset and provides a CLI for training and predicting.

Requirements
- Python 3.8+
- Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Usage

- Train and save a model:

```bash
python main.py train
```

- Predict a single sample (provide four features):

```bash
python main.py predict 5.1 3.5 1.4 0.2
```

- Convenience evaluation (train + report):

```bash
python main.py eval
```

Notes
- The script saves the model to `model.joblib` in the project directory.
- This is meant as a small learning example. You can extend it to use CSV inputs, cross-validation, hyperparameter search, or export to ONNX/PMML.
