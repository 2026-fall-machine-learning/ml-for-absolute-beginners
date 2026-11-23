"""Compare KMeans clustering across a range of k values, tracked with MLflow.

A loose (non-notebook) companion to `k-Means.ipynb`. For each candidate k it
fits a `KMeans` model and logs the k value, inertia, and silhouette score as
an MLflow run, plus an elbow-plot artifact and the fitted model. Run it, then
inspect the results with `mlflow ui`.

Usage:
    python kmeans_mlflow.py
    python kmeans_mlflow.py --data data/tips.csv --features total_bill size --k-min 2 --k-max 10
"""

from __future__ import annotations

import argparse

import matplotlib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

matplotlib.use("Agg")  # render plots to files instead of popping up a window


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/tips.csv", help="Path to the CSV dataset.")
    parser.add_argument(
        "--features",
        nargs="+",
        default=["total_bill", "size"],
        help="Numeric columns to cluster on.",
    )
    parser.add_argument("--k-min", type=int, default=2, help="Smallest k to try.")
    parser.add_argument("--k-max", type=int, default=10, help="Largest k to try.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--experiment-name",
        default="kmeans-k-comparison",
        help="MLflow experiment to log runs under.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    df = pd.read_csv(args.data)
    X = df[args.features]

    mlflow.set_experiment(args.experiment_name)

    k_values = range(args.k_min, args.k_max + 1)
    results = []

    with mlflow.start_run(run_name="k-sweep") as parent_run:
        mlflow.log_param("features", args.features)
        mlflow.log_param("k_min", args.k_min)
        mlflow.log_param("k_max", args.k_max)

        for k in k_values:
            with mlflow.start_run(run_name=f"k={k}", nested=True):
                model = KMeans(n_clusters=k, n_init=10, random_state=args.random_state)
                labels = model.fit_predict(X)

                inertia = model.inertia_
                # Silhouette score is undefined for k=1 (needs >= 2 clusters).
                sil_score = silhouette_score(X, labels) if k >= 2 else float("nan")

                mlflow.log_param("k", k)
                mlflow.log_metric("inertia", inertia)
                if k >= 2:
                    mlflow.log_metric("silhouette_score", sil_score)

                mlflow.sklearn.log_model(model, name="model")

                results.append({"k": k, "inertia": inertia, "silhouette_score": sil_score})
                print(f"k={k:>2}  inertia={inertia:,.2f}  silhouette={sil_score:.4f}")

        results_df = pd.DataFrame(results)
        best_k_row = results_df.loc[results_df["silhouette_score"].idxmax()]
        mlflow.log_metric("best_k", best_k_row["k"])
        mlflow.log_metric("best_silhouette_score", best_k_row["silhouette_score"])

        elbow_path = "elbow_plot.png"
        plt.figure(figsize=(7, 5))
        plt.plot(results_df["k"], results_df["inertia"], marker="o")
        plt.axvline(x=best_k_row["k"], color="red", linestyle="--", label=f"best k = {int(best_k_row['k'])}")
        plt.xlabel("Number of clusters (k)")
        plt.ylabel("Inertia (within-cluster sum of squares)")
        plt.title("Elbow plot for KMeans")
        plt.xticks(list(k_values))
        plt.legend()
        plt.savefig(elbow_path)
        plt.close()
        mlflow.log_artifact(elbow_path)

        print(f"\nBest k by silhouette score: {int(best_k_row['k'])}")
        print(f"MLflow run: {parent_run.info.run_id}")
        print("View results with: mlflow ui")


if __name__ == "__main__":
    main()
