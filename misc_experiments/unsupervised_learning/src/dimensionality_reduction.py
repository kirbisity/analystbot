import os
import sys
import argparse
import numpy as np
import pandas as pd
import csv_reader

from sklearn.decomposition import PCA
from sklearn.decomposition import FastICA
from sklearn import random_projection
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_blobs

import matplotlib.pyplot as plt

def run(df, name):
    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df)

    # DecisionTree
    if name == "PCA":
        pca = PCA(n_components=0.95)
        reduced_data = pca.fit_transform(df_scaled)
        reduced_df = pd.DataFrame(reduced_data)
        eigenvalues = pca.explained_variance_

    elif name == "ICA":
        ica = FastICA(n_components=5, random_state=42)
        reduced_data = ica.fit_transform(df_scaled)
        reduced_df = pd.DataFrame(reduced_data)

    elif name == "RP":
        rp = random_projection.GaussianRandomProjection(n_components=5)
        reduced_data = rp.fit_transform(df_scaled)
        reduced_df = pd.DataFrame(reduced_data)

    elif name == "TSNE":
        tsne = TSNE(n_components=2, learning_rate=200, init="random", random_state=42)
        reduced_data = tsne.fit_transform(df_scaled)
        reduced_df = pd.DataFrame(reduced_data)
    else:
        reduced_df = df

    print(f"{name} reduced features from {df.shape[1]} to {reduced_df.shape[1]}")
    return reduced_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", help="dataset")
    parser.add_argument("-c", action="append", help="feature")
    args = parser.parse_args()
    filename = args.d
    cols = args.c
    print(cols)

    dataset_name = "_".join(filename.split(".")[0].split("/")[-1].split("_")[:2])
    df = csv_reader.read_data(filename)

    # only use select columns provided in the argument
    df = df[cols]
    df = df[:50]

    methods = [
        "PCA",
        "ICA",
        "RP",
        "TSNE"
    ]
    for name in methods:
        run(df, name)
