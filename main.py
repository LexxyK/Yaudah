from __future__ import annotations

import argparse
import json
import os
from typing import Sequence

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = "model.joblib"


def build_pipeline(random_state: int = 42) -> Pipeline:
	return Pipeline([
		("scaler", StandardScaler()),
		("clf", RandomForestClassifier(random_state=random_state)),
	])


def train(test_size: float = 0.2, random_state: int = 42) -> float:
	data = load_iris()
	X = data.data
	y = data.target
	X_train, X_test, y_train, y_test = train_test_split(
		X, y, test_size=test_size, random_state=random_state, stratify=y
	)

	pipe = build_pipeline(random_state=random_state)
	pipe.fit(X_train, y_train)

	preds = pipe.predict(X_test)
	acc = accuracy_score(y_test, preds)

	print(f"Accuracy: {acc:.4f}")
	print(classification_report(y_test, preds, target_names=data.target_names))

	# Save both pipeline and target names for nicer output when predicting
	joblib.dump({"pipeline": pipe, "target_names": list(data.target_names)}, MODEL_PATH)
	print(f"Saved trained model to '{MODEL_PATH}'")
	return acc


def predict(sample: Sequence[float]) -> None:
	if not os.path.exists(MODEL_PATH):
		raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found. Run `train` first.")

	obj = joblib.load(MODEL_PATH)
	pipe: Pipeline = obj["pipeline"]
	target_names = obj.get("target_names")

	arr = np.array(sample, dtype=float).reshape(1, -1)
	pred = int(pipe.predict(arr)[0])
	proba = None
	if hasattr(pipe, "predict_proba"):
		proba = pipe.predict_proba(arr)[0].tolist()

	out = {
		"predicted_label": pred,
		"predicted_name": target_names[pred] if target_names is not None else str(pred),
		"probabilities": proba,
	}
	print(json.dumps(out, indent=2))


def parse_args():
	parser = argparse.ArgumentParser(description="Simple ML example using Iris dataset")
	sub = parser.add_subparsers(dest="cmd")

	p_train = sub.add_parser("train", help="Train a model and save it to disk")
	p_train.add_argument("--test-size", type=float, default=0.2, help="Proportion for test split")
	p_train.add_argument("--random-state", type=int, default=42)

	p_predict = sub.add_parser("predict", help="Predict a single sample (provide 4 features)")
	p_predict.add_argument("features", nargs=4, type=float, help="Four numeric features: sepal_len sepal_wid petal_len petal_wid")

	p_eval = sub.add_parser("eval", help="Train and print evaluation (convenience)")

	return parser.parse_args()


def main() -> None:
	args = parse_args()
	if args.cmd == "train":
		train(test_size=args.test_size, random_state=args.random_state)
	elif args.cmd == "predict":
		predict(args.features)
	elif args.cmd == "eval":
		train()
	else:
		print("No command given. Running a full train + example predict.")
		train()
		data = load_iris()
		example = data.data[0].tolist()
		print("Example sample (first row of dataset):", example)
		predict(example)


if __name__ == "__main__":
	main()

