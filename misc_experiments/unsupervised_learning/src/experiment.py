import os
import sys
import argparse
import numpy as np
import pandas as pd
import csv_reader
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, validation_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize, OneHotEncoder
# Project files
import clustering as cl
import dimensionality_reduction as dr
import trainer as tr

DATASET = {
    "credit_score": {
        "name": "data/credit_score_labelled.csv",
        "truth": "DEFAULT",
        "scale": False,
        "n": { # The optimal number of clusters found from step 0 using silhouette score
            "ExpectationMaximization": 2,
            "KMeans": 2,
        },
        "enable": True
    },
    "human_activity": {
        "name": "data/human_activity_labelled.csv",
        "truth": "class",
        "scale": True,
        "n": { # The optimal number of clusters found from step 0 using silhouette score
            "ExpectationMaximization": 5,
            "KMeans": 6,
        },
        "enable": True
    },
    "us_company": {
        "name": "data/us_company_data_clean_labelled.csv",
        "truth": "conclusion",
        "n": { # The optimal number of clusters found from step 0 using silhouette score
            "ExpectationMaximization": 2,
            "KMeans": 3,
        },
        "enable": False
    },
}


def getColNames(df_in, fileinfo):
    truth_col = fileinfo["truth"]
    feature_cols = df_in.select_dtypes(include=["number"]).columns.tolist()
    feature_cols = [c for c in feature_cols if c != truth_col]
    return truth_col, feature_cols


def readFile(fileinfo):
    """
    read file and scale the data
    """
    dataset_name = "_".join(fileinfo["name"].split(".")[0].split("/")[-1].split("_")[:2])
    df = csv_reader.read_data(fileinfo["name"])
    df = df.fillna(0)
    _, feature_cols = getColNames(df, fileinfo)
    if fileinfo["scale"] == True:
        scaler = StandardScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
    return dataset_name, df


def step0():
    """
    Find the number of cluster of each data set using silhouette_scores
    """
    print("Running Step 0 ...")

    for f in DATASET.values():
        if not f["enable"]:
            continue

        dataset_name, df = readFile(f)

        # only use select columns provided in the argument
        
        _, clustering_cols = getColNames(df, f)
        df = df[clustering_cols]

        methods = [
            "ExpectationMaximization",
            "KMeans",
        ]
        for name in methods:
            n_range = range(2, 8)
            n_list = []
            silhouette_scores = []
            for n in n_range:
                try:
                    silhouette_avg = cl.run_silhouette(df, name, n, dataset_name)
                    n_list.append(n)
                    silhouette_scores.append(silhouette_avg)
                except Exception as ex:
                    print(ex)
                    continue

            plt.figure()
            plt.plot(n_list, silhouette_scores, marker="o")
            plt.xlabel("Number of Components (n_components)")
            plt.ylabel("Silhouette Score")
            plt.title("Silhouette Score vs. Number of Components")
            # Save the figure
            plt.savefig(f"output/{dataset_name}_{name}_silhouette_vs_n")
            plt.clf


def create_graph(dataset_name, name, df_in, labels_in, feature1, feature2):
    plt.scatter(df_in.iloc[:, 0], df_in.iloc[:, 1], c=labels_in, cmap="viridis", edgecolor="k", s=150)
    plt.xlabel(feature1)
    plt.ylabel(feature2)
    plt.title(f"{dataset_name} {name} Clustering")
    plt.colorbar()
    # Save the figure
    plt.savefig(f"output/{dataset_name}_{name}_silhouette_vs_n")
    plt.clf


def step1():
    """
    Run clustering and evaluate
    """
    print("Running Step 1 ...")

    for f in DATASET.values():
        if not f["enable"]:
            continue

        dataset_name, df = readFile(f)

        truth_col, clustering_cols = getColNames(df, f)

        methods = [
            "ExpectationMaximization",
            "KMeans",
        ]
        for name in methods:
            n = f["n"][name]
            silhouette_avg, ari_score, res_df = cl.run_evaluation(df, clustering_cols, truth_col, name, n, dataset_name)
            print(f"{dataset_name} {name} Silhouette Score: {silhouette_avg:.8f}")
            print(f"{dataset_name} {name} ARI Score: {ari_score:.8f}")

            create_graph(dataset_name, name, df, res_df["cluster"], clustering_cols[0], clustering_cols[1])




def step2():
    """
    Run dimensionality reduction
    """
    print("Running Step 2 ...")

    for f in DATASET.values():

        if not f["enable"]:
            continue

        dataset_name, df = readFile(f)

        dr_methods = [
            "PCA",
            "ICA",
            "RP",
            "TSNE"
        ]

        truth_col, dr_cols = getColNames(df, f)

        for dr_name in dr_methods:
            reduced_df = dr.run(df[dr_cols], dr_name)


def step3():
    """
    Run dimensionality reduction then clustering
    """
    print("Running Step 3 ...")

    for f in DATASET.values():
        if not f["enable"]:
            continue

        dataset_name, df = readFile(f)

        dr_methods = [
            "PCA",
            "ICA",
            "RP",
            "TSNE"
        ]
        methods = [
            "ExpectationMaximization",
            "KMeans",
        ]

        truth_col, dr_cols = getColNames(df, f)

        for dr_name in dr_methods:
            reduced_df = dr.run(df[dr_cols], dr_name)
            clustering_cols = reduced_df.columns.tolist()
            reduced_df[truth_col] = df[truth_col]

            for name in methods:
                n = f["n"][name]
                silhouette_avg, ari_score, res_df = cl.run_evaluation(reduced_df, clustering_cols, truth_col, name, n, dataset_name)
                print(f"{dataset_name} {dr_name} {name} Silhouette Score: {silhouette_avg:.8f}")
                print(f"{dataset_name} {dr_name} {name} ARI Score: {ari_score:.8f}")
                create_graph(f"{dataset_name} {dr_methods}", name, df, res_df["cluster"], clustering_cols[0], clustering_cols[1])


def runNeuralNetworks(c_name, X, y, feature_cols_in, label_col_in):
    """
    Helper function to run Neural Networks classification
    """
    test_size = 0.2
    is_scale = False

    # Fill in null data to avoid errors
    X.fillna(X.mean(), inplace=True)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    n_classes = len(np.unique(y_test))

    # Scale the features
    if is_scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    classifier = tr.fit_NeuralNetworks(X_train, y_train)
    y_pred = classifier.predict(X_test)
    tr.print_class_count(n_classes, y_pred)
    tr.print_testing_scores(c_name, y_test, y_pred, n_classes)


def step4():
    """
    Run dimensionality reduction then classification
    """
    print("Running Step 4 ...")

    label_encoder = LabelEncoder()

    for f in DATASET.values():
        if not f["enable"]:
            continue

        dataset_name, df = readFile(f)
        c_name = f"{dataset_name} NeuralNetworks (A1 Baseline)"

        label_col, b_feature_cols = getColNames(df, f)

        bX, by = tr.convert_dataset_to_xy(df, b_feature_cols, label_col, label_encoder)
        runNeuralNetworks(c_name, bX, by, b_feature_cols, label_col)

        dr_methods = [
            "PCA",
            "ICA",
            "RP",
            "TSNE"
        ]

        label_col, dr_cols = getColNames(df, f)

        for dr_name in dr_methods:
            c_name = f"{dataset_name} NeuralNetworks ({dr_name})"

            reduced_df = dr.run(df[dr_cols], dr_name)
            dr_feature_cols = reduced_df.columns.tolist()
            reduced_df[label_col] = df[label_col]

            drX, dry = tr.convert_dataset_to_xy(reduced_df, dr_feature_cols, label_col, label_encoder)
            runNeuralNetworks(c_name, drX, dry, dr_feature_cols, label_col)


def step5():
    """
    Run clustering then use clustering output for classification
    """
    print("Running Step 5 ...")

    label_encoder = LabelEncoder()

    for f in DATASET.values():
        if not f["enable"]:
            continue

        dataset_name, df = readFile(f)

        truth_col, clustering_cols = getColNames(df, f)

        methods = [
            "ExpectationMaximization",
            "KMeans",
        ]
        for name in methods:
            n = f["n"][name]
            c_name = f"NeuralNetworks ({name})"
            clustered_df = cl.run_clustering(df, clustering_cols, name, n, dataset_name)

            encoder = OneHotEncoder(sparse=False)
            cluster_features = encoder.fit_transform(clustered_df[["cluster"]])
            cluster_output_cols = []
            for i, col in enumerate(encoder.get_feature_names_out(["cluster"])):
                cluster_output_cols.append(col)
                clustered_df[col] = cluster_features[:, i]

            classifier_cols = clustering_cols + cluster_output_cols

            cX, cy = tr.convert_dataset_to_xy(clustered_df, classifier_cols, truth_col, label_encoder)
            runNeuralNetworks(c_name, cX, cy, classifier_cols, truth_col)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", action="append", help="step")
    args = parser.parse_args()
    steps = [int(s) for s in args.s]

    for step in steps:
        if step == 0:
            step0()
        if step == 1:
            step1()
        elif step == 2:
            step2()
        elif step == 3:
            step3()
        elif step == 4:
            step4()
        elif step == 5:
            step5()
