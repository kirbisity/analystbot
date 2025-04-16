import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, validation_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)

# Decision Trees
from sklearn.tree import DecisionTreeClassifier

# Neural Networks
from sklearn.neural_network import MLPClassifier


def read_data(filename):
    if filename.endswith(".csv"):
        df = pd.read_csv(filename)
    return df


def filter_dataframe(df, column, lower_bound, upper_bound):
    df = df[df[column] <= upper_bound]
    df = df[df[column] >= lower_bound]
    return df


def convert_dataset_to_xy(df, x_cols, y_col, label_encoder):
    """Convert dataset to use a certain column as the label
    Args:
        df : dataset.
        x_cols : selected column name as features.
        y_col : selected column name as label
    """
    df[y_col] = label_encoder.fit_transform(df[y_col])

    X = df.drop(y_col, axis=1)
    X = X[x_cols]
    y = df[y_col]
    return X, y


def fit_DecisionTree(X_train_in, y_train_in):
    """
    Fit a Decision Tree classifier to the training data.

    Args:
        X_train_in (numpy.array): Training feature dataset.
        y_train_in (numpy.array): Training label.

    Returns:
        classifier (DecisionTreeClassifier): A fitted Decision Tree classifier.
    """
    classifier = DecisionTreeClassifier(random_state=42)
    classifier.fit(X_train_in, y_train_in)
    return classifier


def fit_NeuralNetworks(X_train_in, y_train_in):
    """
    Fit a Neural Network (MLPClassifier) to the training data.

    Args:
        X_train_in (numpy.array): Training feature dataset.
        y_train_in (numpy.array): Training labels.

    Returns:
        classifier (MLPClassifier): A fitted MLPClassifier instance.
    """
    classifier = MLPClassifier(
        hidden_layer_sizes=(100,),
        max_iter=300,
        activation="relu",
        solver="adam",
        random_state=42,
    )
    classifier.fit(X_train_in, y_train_in)
    return classifier


def plot_validation_curve(
    name,
    classifier_in,
    X_train_in,
    y_train_in,
    param_name_in,
    param_range_in,
    cv=5,
    scoring="accuracy",
):
    """
    Plot the validation curve for a given classifier to see how model performance (accuracy) changes with different parameter values.

    Args:
        name (str): Name of the classifier, used in the plot title.
        classifier_in (classifier object): The machine learning classifier to evaluate.
        X_train_in (numpy.ndarray): Feature set for training the model.
        y_train_in (numpy.ndarray): Labels for the training set.
        param_name_in (str): Name of the parameter for which the validation curve is plotted.
        param_range_in (list): Range of values for the parameter specified in param_name_in.
        cv (int, optional): Number of folds in cross-validation. Defaults to 5.
        scoring (str, optional): Metric used for evaluating the model's performance. Defaults to "accuracy".
    """
    train_scores, test_scores = validation_curve(
        classifier_in,
        X_train_in,
        y_train_in,
        param_name=param_name_in,
        param_range=param_range_in,
        cv=cv,
        scoring=scoring,
    )

    # Calculate mean and standard deviation for training set scores
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)

    # Calculate mean and standard deviation for test set scores
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    # Plotting validation curve
    plt.figure(figsize=(10, 6))
    plt.plot(param_range_in, train_mean, label="Training score", color="r")
    plt.plot(param_range_in, test_mean, label="Cross-validation score", color="g")

    plt.fill_between(
        param_range_in,
        train_mean - train_std,
        train_mean + train_std,
        color="r",
        alpha=0.2,
    )
    plt.fill_between(
        param_range_in, test_mean - test_std, test_mean + test_std, color="g", alpha=0.2
    )

    plt.title(f"{name} Validation Curve with Different {param_name_in}")
    plt.xlabel(f"{param_name_in}")
    plt.ylabel("print_testing_scores Score")
    plt.ylim(0, 1)
    plt.legend(loc="best")

    # Save the figure
    plt.savefig(f"output/{name}_validation_curve_plot_{param_name_in}")
    plt.clf


def plot_validation_curve_nn(
    name,
    classifier_in,
    X_train_in,
    y_train_in,
    param_name_in,
    param_range_in,
    cv=5,
    scoring="accuracy",
):
    """
    Plot the validation curve for Neural networks classifier to see how model performance (accuracy) changes with different parameter values.

    Args:
        name (str): Name of the classifier, used in the plot title.
        classifier_in (classifier object): The machine learning classifier to evaluate.
        X_train_in (numpy.ndarray): Feature set for training the model.
        y_train_in (numpy.ndarray): Labels for the training set.
        param_name_in (str): Name of the parameter for which the validation curve is plotted.
        param_range_in (list): Range of values for the parameter specified in param_name_in.
        cv (int, optional): Number of folds in cross-validation. Defaults to 5.
        scoring (str, optional): Metric used for evaluating the model's performance. Defaults to "accuracy".
    """
    train_scores, test_scores = validation_curve(
        classifier_in,
        X_train_in,
        y_train_in,
        param_name=param_name_in,
        param_range=param_range_in,
        cv=cv,
        scoring=scoring,
    )

    # Calculate mean and standard deviation for training set scores
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)

    # Calculate mean and standard deviation for test set scores
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    plt.figure(figsize=(10, 6))
    plt.plot(param_range_in, train_mean, label="Training score", color="r")
    plt.plot(param_range_in, test_mean, label="Cross-validation score", color="g")

    plt.fill_between(
        [p[0] for p in param_range_in],
        train_mean - train_std,
        train_mean + train_std,
        color="r",
        alpha=0.2,
    )
    plt.fill_between(
        [p[0] for p in param_range_in],
        test_mean - test_std,
        test_mean + test_std,
        color="g",
        alpha=0.2,
    )

    plt.xlabel(f"{param_name_in}")
    plt.ylabel("Accuracy Score")
    plt.ylim(0, 1)
    plt.title(f"{name} Validation Curve with Different {param_name_in}")
    plt.legend()

    # Save the figure
    plt.savefig(f"output/{name}_validation_curve_plot_{param_name_in}")
    plt.clf


def train(name, df, features, label):
    test_size = 0.2
    is_scale = True
    label_encoder = LabelEncoder()

    X, y = convert_dataset_to_xy(df, features, label, label_encoder)

    # Fill in null data to avoid errors
    X.fillna(X.mean(), inplace=True)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    # Scale the features
    if is_scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    n_classes = len(np.unique(y_test))

    if name == "DecisionTree":
        classifier = fit_DecisionTree(X_train, y_train)
        y_pred = classifier.predict(X_test)

    if name == "NeuralNetworks":
        classifier = fit_NeuralNetworks(X_train, y_train)
        y_pred = classifier.predict(X_test)

        param_name = "hidden_layer_sizes"
        param_range = [(10,), (50,), (100,), (150,)]

        """
        plot_validation_curve_nn(
            f"{name}",
            MLPClassifier(max_iter=200, random_state=42),
            X_train,
            y_train,
            param_name,
            param_range,
        )

        param_name = "alpha"
        param_range = [0.001, 0.01, 0.1, 0.2]
        plot_validation_curve(
            f"{name}",
            MLPClassifier(max_iter=200, random_state=42),
            X_train,
            y_train,
            param_name,
            param_range,
        )
        """

    classes = [i for i in range(n_classes)]
    y_true_bin = label_binarize(y_test, classes=classes)
    y_pred_bin = label_binarize(y_pred, classes=classes)

    accuracy = accuracy_score(y_true_bin, y_pred_bin)
    precision = precision_score(y_true_bin, y_pred_bin, average="macro")
    recall = recall_score(y_true_bin, y_pred_bin, average="macro")
    f1 = f1_score(y_true_bin, y_pred_bin, average="macro")
    roc_auc = roc_auc_score(y_true_bin, y_pred_bin, average="macro", multi_class="ovr")

    return accuracy, precision, recall, f1, roc_auc


if __name__ == "__main__":
    # The following main function are for test and development purposes, not part of assignment
    if False:
        name = "DecisionTree"
        filename = "data/human_activity_labelled.csv"
        features = [
            "32_hu1",
            "32_hu2",
            "32_hu3",
            "32_hu4",
            "32_hu5",
            "32_hu6",
            "32_hu7",
        ]
        label = "class"

        df = read_data(filename)
        cols = [c for c in df.columns]
        state = [
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
        fs = "1 1 0 0 1 0 0 0 1 0 1 0 0 1 1 0 0 1 0 0 0 1 1 0 1 1 1 1 1 1 1 1 1 0 1"
        state = [int(i) for i in fs.split()]
        print(state)
        features = [cols[i] for i, f in enumerate(state) if f]
        print(
            ", ".join(
                [
                    "$"
                    + f.split("_")[1].replace("hu", "M_")
                    + "(\\tau="
                    + f.split("_")[0]
                    + ")$"
                    for f in features
                ]
            )
        )

        accuracy, precision, recall, f1, roc_auc = train(name, df, features, label)
        # print(len(cols))

        print(f"{name} Accuracy : {accuracy:.4f}")
        print(f"{name} Precision: {precision:.4f}")
        print(f"{name} Recall   : {recall:.4f}")
        print(f"{name} F1 Score : {f1:.4f}")
        print(f"{name} ROC-AUC  : {roc_auc:.4f}")

    if True:
        name = "NeuralNetworks"
        filename = "data/human_activity_labelled.csv"
        label = "class"

        df = read_data(filename)
        cols = [c for c in df.columns]
        fs = "1 1 0 0 1 0 0 0 1 0 1 0 0 1 1 0 0 1 0 0 0 1 1 0 1 1 1 1 1 1 1 1 1 0 1"
        state = [int(i) for i in fs.split()]
        features = [cols[i] for i, f in enumerate(state) if f]
        print(features)

        accuracy, precision, recall, f1, roc_auc = train(name, df, features, label)
        # print(len(cols))

        print(f"{name} Accuracy : {accuracy:.4f}")
        print(f"{name} Precision: {precision:.4f}")
        print(f"{name} Recall   : {recall:.4f}")
        print(f"{name} F1 Score : {f1:.4f}")
        print(f"{name} ROC-AUC  : {roc_auc:.4f}")
