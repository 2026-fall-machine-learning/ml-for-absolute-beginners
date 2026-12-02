"""Compare Logistic Regression vs. SVM on the penguins dataset with MLflow.

Mirrors the preprocessing/training steps from `Logistic Regression.ipynb` and
`SVM.ipynb`, but runs both models back-to-back against the *same* train/test
split and logs each as its own MLflow run inside one shared experiment. That
way they show up side by side in the MLflow UI (runs table, metric charts,
parallel-coordinates plot) instead of being two notebooks you have to
cross-reference by hand.

Usage:
    uv run python logreg_vs_svm_mlflow.py
    uv run mlflow ui   # then open http://127.0.0.1:5000 and pick the experiment
"""

from __future__ import annotations

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# One experiment for "this dataset/problem", one run per model. Two separate
# experiments would hide the models from each other in the UI's compare view.
EXPERIMENT_NAME = "penguins-species-classification"
RANDOM_STATE = 42  # fixed so every model trains/evaluates on the same split


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv("data/penguins.csv")
    df = df.dropna()
    df = pd.get_dummies(df, columns=["island", "sex"])
    X = df.drop("species", axis=1)
    y = df["species"]
    return X, y


def log_run(run_name, model, X_train, X_test, y_train, y_test) -> None:
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("model_type", run_name)
        mlflow.log_params(model.get_params())

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        report = classification_report(y_test, predictions, output_dict=True)

        mlflow.log_metric("accuracy", accuracy_score(y_test, predictions))
        mlflow.log_metric("precision_macro", report["macro avg"]["precision"])
        mlflow.log_metric("recall_macro", report["macro avg"]["recall"])
        mlflow.log_metric("f1_macro", report["macro avg"]["f1-score"])

        mlflow.sklearn.log_model(model, name="model")

        print(f"{run_name}: accuracy={accuracy_score(y_test, predictions):.4f}")


def main() -> None:
    mlflow.set_experiment(EXPERIMENT_NAME)

    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, shuffle=True, random_state=RANDOM_STATE
    )

    # Logistic Regression: trained directly on the one-hot encoded features,
    # same as Logistic Regression.ipynb.
    log_run("logistic_regression", LogisticRegression(max_iter=1000), X_train, X_test, y_train, y_test)

    # SVM: same split, but features are standardized first, same as SVM.ipynb.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    log_run("svm", SVC(), X_train_scaled, X_test_scaled, y_train, y_test)


if __name__ == "__main__":
    main()
