"""Export anonymised holdout probabilities and metrics for the static site."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from titanic import SEED, make_pipeline, prepare_features

MODELS = {
    "logistic": ("Логистическая регрессия", LogisticRegression(max_iter=1000, random_state=SEED)),
    "forest": (
        "Случайный лес",
        RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=3, random_state=SEED),
    ),
    "boosting": ("Градиентный бустинг", GradientBoostingClassifier(random_state=SEED)),
}


def export(source):
    data = pd.read_csv(source)
    features = prepare_features(data)
    labels = data["Survived"].astype(int)
    train, holdout, y_train, y_holdout = train_test_split(
        features, labels, test_size=0.20, stratify=labels, random_state=SEED
    )

    models = {}
    for key, (name, model) in MODELS.items():
        # The extended variant won cross-validation for all three models in the report.
        pipeline, columns = make_pipeline(model, name, extended=True)
        pipeline.fit(train, y_train)
        probabilities = pipeline.predict_proba(holdout)[:, 1]
        models[key] = {
            "name": name,
            "rocAuc": round(roc_auc_score(y_holdout, probabilities), 6),
            "probabilities": probabilities.round(8).tolist(),
        }
        if key == "boosting":
            scores = permutation_importance(
                pipeline, holdout[columns], y_holdout, n_repeats=25,
                scoring="roc_auc", random_state=SEED,
            )
            ranked = sorted(zip(columns, scores.importances_mean), key=lambda row: row[1], reverse=True)

    return {
        "datasetRows": len(data),
        "trainingRows": len(train),
        "holdoutRows": len(holdout),
        "sourceSha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "actual": y_holdout.tolist(),
        "models": models,
        "importance": {name: round(float(score), 6) for name, score in ranked[:3]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path, default=Path("assets/results.json"), nargs="?")
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(export(args.data), ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
