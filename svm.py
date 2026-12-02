"""Sweep SVM's C hyperparameter and log soft-vs-hard margin behavior to MLflow.

`C` controls how much the SVM is "allowed" to let points sit inside (or on
the wrong side of) the margin:
  - small C  -> soft margin: wide margin, more points tolerated inside it,
               more support vectors, less risk of overfitting
  - large C  -> hard margin: narrow margin, fewer points tolerated,
               fewer support vectors, more risk of overfitting

Uses a *linear* kernel on two features (bill_length_mm, bill_depth_mm) so the
margin width (2 / ||w||) can be computed and plotted directly -- the same
math the book describes, made visible instead of abstract.

Each C value becomes its own MLflow run (same experiment), with the margin
width, support-vector count, and a boundary+margin plot logged per run, so
you can click through runs in the MLflow UI and watch the margin shrink as
C increases.

Usage:
    uv run python svm.py
    uv run mlflow ui   # then open http://127.0.0.1:5000
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

matplotlib.use("Agg")  # no display needed; we only save/log figures

EXPERIMENT_NAME = "svm-soft-vs-hard-margin"
RANDOM_STATE = 42
FEATURES = ["bill_length_mm", "bill_depth_mm"]  # 2D so the margin is plottable
C_VALUES = [0.01, 0.1, 1, 10, 100, 1000]


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv("data/penguins.csv").dropna()
    X = df[FEATURES]
    y = df["species"]
    return X, y


def plot_margin(model: SVC, X, y, C: float) -> plt.Figure:
    """Draw points, decision boundary, margin lines, and circled support vectors.

    Only meaningful for a 2-feature, linear-kernel model: the boundary is
    w . x + b = 0, and the margins are w . x + b = +-1, at distance
    1 / ||w|| from the boundary on each side.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    for label in y.unique():
        mask = y == label
        ax.scatter(X[mask, 0], X[mask, 1], label=label, s=20, alpha=0.7)

    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    xx, yy = np.meshgrid(np.linspace(*xlim, 300), np.linspace(*ylim, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    decision = model.decision_function(grid)

    # Multiclass: decision_function returns one column per class pair/class.
    # Plot the boundary/margin for class 0 vs. the rest so there's always
    # exactly one boundary + two margin lines to look at.
    z = decision[:, 0] if decision.ndim > 1 else decision
    z = z.reshape(xx.shape)
    ax.contour(xx, yy, z, levels=[-1, 0, 1], linestyles=["--", "-", "--"], colors="k")

    ax.scatter(
        model.support_vectors_[:, 0],
        model.support_vectors_[:, 1],
        s=120,
        facecolors="none",
        edgecolors="k",
        linewidths=1.5,
        label="support vectors",
    )

    ax.set_xlabel(f"{FEATURES[0]} (scaled)")
    ax.set_ylabel(f"{FEATURES[1]} (scaled)")
    ax.set_title(f"C = {C}  |  {len(model.support_vectors_)} support vectors")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def margin_width(model: SVC) -> float:
    """2 / ||w|| for the first one-vs-rest hyperplane -- the classic SVM margin formula."""
    w = model.coef_[0]
    return 2 / np.linalg.norm(w)


def main() -> None:
    mlflow.set_experiment(EXPERIMENT_NAME)

    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, shuffle=True, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    for C in C_VALUES:
        with mlflow.start_run(run_name=f"C={C}"):
            model = SVC(kernel="linear", C=C)
            model.fit(X_train_scaled, y_train)
            predictions = model.predict(X_test_scaled)
            width = margin_width(model)
            n_support = len(model.support_vectors_)

            mlflow.log_param("C", C)
            mlflow.log_param("kernel", "linear")
            mlflow.log_metric("accuracy", accuracy_score(y_test, predictions))
            mlflow.log_metric("margin_width", width)
            mlflow.log_metric("n_support_vectors", n_support)
            mlflow.sklearn.log_model(model, name="model")

            fig = plot_margin(model, X_train_scaled, y_train.reset_index(drop=True), C)
            mlflow.log_figure(fig, "margin.png")
            plt.close(fig)

            print(
                f"C={C:<8} margin_width={width:.3f}  "
                f"support_vectors={n_support:<4} accuracy={accuracy_score(y_test, predictions):.3f}"
            )


if __name__ == "__main__":
    main()
