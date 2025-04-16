import os
import sys
import argparse
import numpy as np
import pandas as pd
import csv_reader

from sklearn.mixture import GaussianMixture
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics import adjusted_rand_score


def run_silhouette(df, name, n, dataset_name=""):
    clustered_df = df.copy()
    FILE = False
    # Next we will run clustering for each of the 2 algorithms
    # DecisionTree
    if name == "ExpectationMaximization":
        gmm = GaussianMixture(n_components=n, random_state=42)
        gmm.fit(clustered_df)
        clustered_df["cluster"] = gmm.predict(clustered_df)

    # K-means
    elif name == "KMeans":
        kmeans = KMeans(n_clusters=n, random_state=42)
        kmeans.fit(clustered_df)
        clustered_df["cluster"] = kmeans.predict(clustered_df)

    # Calculate the Silhouette Score
    silhouette_avg = silhouette_score(clustered_df.drop("cluster", axis=1), clustered_df["cluster"])
    print(f"{dataset_name} {name} Silhouette Score: {silhouette_avg}")

    if FILE:
        clustered_df.to_csv(f"output/clustered_{dataset_name}_{name}.csv", index=False)

    return silhouette_avg


def run_evaluation(df, clustering_cols, truth_col, name, n, dataset_name=""):
    clustered_df = df.copy()
    FILE = False
    # Next we will run clustering for each of the 2 algorithms
    # DecisionTree
    if name == "ExpectationMaximization":
        gmm = GaussianMixture(n_components=n, random_state=42)
        gmm.fit(clustered_df[clustering_cols])
        clustered_df["cluster"] = gmm.predict(clustered_df[clustering_cols])

    # K-means
    elif name == "KMeans":
        kmeans = KMeans(n_clusters=n, random_state=42)
        kmeans.fit(clustered_df[clustering_cols])
        clustered_df["cluster"] = kmeans.predict(clustered_df[clustering_cols])

    # Calculate the Silhouette Score
    silhouette_avg = silhouette_score(clustered_df[clustering_cols], clustered_df["cluster"])

    # Calculate the Adjusted Rand Index
    ari_score = adjusted_rand_score(clustered_df[truth_col], clustered_df["cluster"])

    if FILE:
        clustered_df.to_csv(f"output/clustered_{dataset_name}_{name}.csv", index=False)
    
    return silhouette_avg, ari_score, clustered_df


def run_clustering(df, clustering_cols, name, n, dataset_name=""):
    clustered_df = df.copy()
    FILE = False
    # Next we will run clustering for each of the 2 algorithms
    # DecisionTree
    if name == "ExpectationMaximization":
        gmm = GaussianMixture(n_components=n, random_state=42)
        gmm.fit(clustered_df[clustering_cols])
        clustered_df["cluster"] = gmm.predict(clustered_df[clustering_cols])

    # K-means
    elif name == "KMeans":
        kmeans = KMeans(n_clusters=n, random_state=42)
        kmeans.fit(clustered_df[clustering_cols])
        clustered_df["cluster"] = kmeans.predict(clustered_df[clustering_cols])

    # Calculate the Silhouette Score
    silhouette_avg = silhouette_score(clustered_df[clustering_cols], clustered_df["cluster"])
    print(f"{dataset_name} {name} Silhouette Score: {silhouette_avg}")

    if FILE:
        clustered_df.to_csv(f"output/clustered_{dataset_name}_{name}.csv", index=False)

    return clustered_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", help="dataset")
    parser.add_argument("-c", action="append", help="feature")
    args = parser.parse_args()
    filename = args.d
    cols = args.c

    dataset_name = "_".join(filename.split(".")[0].split("/")[-1].split("_")[:2])
    df = csv_reader.read_data(filename)

    # only use select columns provided in the argument
    df = df[cols]
    df = df[:50]


