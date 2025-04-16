import os
import sys
import argparse
import numpy as np
import pandas as pd
import csv_reader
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

import matplotlib.pyplot as plt

# Decision Trees
from sklearn.tree import DecisionTreeClassifier

# Neural Networks
from sklearn.neural_network import MLPClassifier

# Boosted Decision Trees
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier

# SVM
from sklearn.svm import SVC

# KNN
from sklearn.neighbors import KNeighborsClassifier

import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)


def split_dataset(X, y, p):
    """Split dataset into training and test sets.
    Args:
        X : dataset.
        y : labels.
        p (float): Decimal value that determines the percentage of the data
                   that will be the training data.
    Returns:
        tuple: Four-element tuple containing:
            Xtrain (numpy.array): Training data.
            ytrain (numpy.array): Training data.
            Xtest (numpy.array): Test data test.
            ytest (numpy.array): Test data labels.
    """
    M = len(X)
    N = int(p * M)

    idxs = np.random.permutation(M)
    idxsTrain = idxs[:N]
    idxsTest = idxs[N:]

    Xtrain = X[idxsTrain]
    ytrain = y[idxsTrain]
    Xtest = X[idxsTest]
    ytest = y[idxsTest]

    return Xtrain, ytrain, Xtest, ytest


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
        y_train_in (numpy.array): Training labels.

    Returns:
        classifier (DecisionTreeClassifier): A fitted Decision Tree classifier.
    """
    classifier = DecisionTreeClassifier(random_state=42)
    classifier.fit(X_train_in, y_train_in)
    return classifier


def fit_BoostedDecisionTree(X_train_in, y_train_in):
    """
    Fit an AdaBoosted Decision Tree classifier to the training data.

    Args:
        X_train_in (numpy.array): Training feature dataset.
        y_train_in (numpy.array): Training labels.

    Returns:
        ada_boost_classifier (AdaBoostClassifier): A fitted AdaBoost classifier with Decision Trees as base estimators.
    """
    base_estimator = DecisionTreeClassifier(random_state=42)
    ada_boost_classifier = AdaBoostClassifier(
        base_estimator=base_estimator, n_estimators=50, random_state=42
    )
    ada_boost_classifier.fit(X_train_in, y_train_in)
    return ada_boost_classifier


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
        hidden_layer_sizes=(100,), max_iter=200, random_state=42, verbose=False
    )
    classifier.fit(X_train_in, y_train_in)
    return classifier


def fit_SVM(X_train_in, y_train_in):
    """
    Fit a Support Vector Machine (SVM) classifier to the training data.

    Args:
        X_train_in (numpy.array): Training feature dataset.
        y_train_in (numpy.array): Training labels.

    Returns:
        classifier (SVC): A fitted SVC instance.
    """
    classifier = SVC(C=1.0, kernel="rbf", probability=True, random_state=42)
    classifier.fit(X_train_in, y_train_in)
    return classifier


def fit_KNN(X_train_in, y_train_in):
    """
    Fit a k-Nearest Neighbors (KNN) classifier to the training data.

    Args:
        X_train_in (numpy.array): Training feature dataset.
        y_train_in (numpy.array): Training labels.

    Returns:
        classifier (KNeighborsClassifier): A fitted KNeighborsClassifier instance.
    """
    classifier = KNeighborsClassifier(n_neighbors=5)
    classifier.fit(X_train_in, y_train_in)
    return classifier


def plot_learning_curve(
    name, classifier_in, X_in, y_in
):
    """
    Plot the learning curve for a given classifier.

    Args:
        name (str): Name of the classifier (for titling the plot).
        classifier_in (classifier object): The classifier to evaluate.
        X_in (numpy.array): The feature dataset.
        y_in (numpy.array): The labels.
    """
    training_errors = []
    cross_validation_errors = []
    testing_errors = []
    train_sizes = np.linspace(0.1, 1, 10)[:-1]
    for train_size in train_sizes:
        X_partial_train, X_partial_test, y_partial_train, y_partial_test = train_test_split(
            X_in, y_in, train_size=train_size, random_state=42
        )
        classifier_in.fit(X_partial_train, y_partial_train)
        training_errors.append(
            1 - classifier_in.score(X_partial_train, y_partial_train)
        )

        # Cross-validation error
        cv_scores = cross_val_score(
            classifier_in, X_partial_train, y_partial_train, cv=5
        )
        cross_validation_errors.append(1 - np.mean(cv_scores))

        testing_errors.append(1 - classifier_in.score(X_partial_test, y_partial_test))

    # Plot training and testing errors as a function of training size
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, training_errors, label="Training Error")
    plt.plot(train_sizes, cross_validation_errors, label="Cross-validation Error")
    plt.xlabel("Training Size")
    plt.ylabel("Error Rate")
    plt.ylim(0, 1)
    plt.title(f"{name} Error Rates vs. Training Size")
    plt.legend()

    # Save the figure
    plt.savefig(f"output/{name}_learning_curve")
    plt.clf


def plot_learning_curve_nn(
    name, classifier_in, X_in, y_in
):
    """
    Plot the learning curve for Neural networks classifier.

    Args:
        name (str): Name of the classifier (for titling the plot).
        classifier_in (classifier object): The classifier to evaluate.
        X_in (numpy.array): The feature dataset.
        y_in (numpy.array): The labels.
    """
    training_errors = []
    cross_validation_errors = []
    testing_errors = []
    train_sizes = np.linspace(0.1, 1, 10)[:-1]
    for train_size in train_sizes:
        X_partial_train, X_partial_test, y_partial_train, y_partial_test = train_test_split(
            X_in, y_in, train_size=train_size, random_state=42
        )
        classifier_in.fit(X_partial_train, y_partial_train)
        training_errors.append(
            1 - classifier_in.score(X_partial_train, y_partial_train)
        )

        # Cross-validation error
        cv_scores = cross_val_score(
            classifier_in, X_partial_train, y_partial_train, cv=5
        )
        cross_validation_errors.append(1 - np.mean(cv_scores))

        testing_errors.append(1 - classifier_in.score(X_partial_test, y_partial_test))

    # Plot training and testing errors as a function of training size
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, training_errors, label="Training Error")
    plt.plot(train_sizes, cross_validation_errors, label="Cross-validation Error")
    plt.xlabel("Training Size")
    plt.ylabel("Error Rate")
    plt.ylim(0, 1)
    plt.title(f"{name} Error Rates vs. Training Size")
    plt.legend()

    # Save the figure
    plt.savefig(f"output/{name}_learning_curve")
    plt.clf

    # Epoch graph
    model = MLPClassifier(random_state=42, max_iter=1, warm_start=True)
    epochs = range(1, 301)
    losses = []

    for _ in epochs:
        model.fit(X_partial_train, y_partial_train)
        losses.append(model.loss_)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, losses, label="Loss Curve")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Learning Curve: Epoch vs. Loss")
    plt.legend()

    # Save the figure
    plt.savefig(f"output/{name}_loss_curve")
    plt.clf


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


def print_class_count(n_classes, y_pred):
    """
    Print the count of predicted instances for each class.

    Args:
        n_classes (int): Number of unique classes in the target variable.
        y_pred (numpy.ndarray): Predicted labels from the classifier.
    """
    classes = [i for i in range(n_classes)]
    for c in classes:
        print(f"Class {c}, count={np.count_nonzero(y_pred == c)}")


def print_cross_validation_scores(
    name, X_train_in, y_train_in, X_test_in, y_test_in, cv=5
):
    """
    Print the training error rate and testing error rate based on cross-validation scores.

    Args:
        name (str): Name of the classifier being evaluated.
        X_train_in (numpy.ndarray): Training data features.
        y_train_in (numpy.ndarray): Training data labels.
        X_test_in (numpy.ndarray): Testing data features.
        y_test_in (numpy.ndarray): Testing data labels.
        cv (int, optional): Number of folds in cross-validation. Defaults to 5.
    """
    # cross validation score
    cv_scores = cross_val_score(classifier, X_train_in, y_train_in, cv=cv)
    training_error_rate = 1 - np.mean(cv_scores)
    print(f"{name} Training Error Rate: {training_error_rate}")

    classifier.fit(X_train_in, y_train_in)
    testing_accuracy = classifier.score(X_test_in, y_test_in)
    testing_error_rate = 1 - testing_accuracy
    print(f"{name} Testing Error Rate: {testing_error_rate}")


def print_testing_scores(name, y_true, y_pred, n_classes):
    """
    Calculate and print accuracy, precision, recall, F1 score, and ROC-AUC score for the classifier.

    Args:
        name (str): Name of the classifier.
        y_true (numpy.ndarray): True labels for the test data.
        y_pred (numpy.ndarray): Predicted labels by the classifier.
        n_classes (int): Number of unique classes in the target variable.
    """
    classes = [i for i in range(n_classes)]
    y_true_bin = label_binarize(y_true, classes=classes)
    y_pred_bin = label_binarize(y_pred, classes=classes)
    accuracy = accuracy_score(y_true_bin, y_pred_bin)
    precision = precision_score(y_true_bin, y_pred_bin, average="macro")
    recall = recall_score(y_true_bin, y_pred_bin, average="macro")
    f1 = f1_score(y_true_bin, y_pred_bin, average="macro")
    roc_auc = roc_auc_score(y_true_bin, y_pred_bin, average="macro", multi_class="ovr")

    print(f"{name} Accuracy : {accuracy:.4f}")
    print(f"{name} Precision: {precision:.4f}")
    print(f"{name} Recall   : {recall:.4f}")
    print(f"{name} F1 Score : {f1:.4f}")
    print(f"{name} ROC-AUC  : {roc_auc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", help="dataset")
    parser.add_argument("--label", help="label")
    parser.add_argument("--feature", action="append", help="feature")

    args = parser.parse_args()

    filename = args.dataset
    feature_cols = args.feature
    label_col = args.label
    test_size = 0.2
    is_scale = False
    dataset_name = "_".join(filename.split(".")[0].split("/")[-1].split("_")[:2])

    label_encoder = LabelEncoder()

    df = csv_reader.read_data(args.dataset)

    X, y = convert_dataset_to_xy(df, feature_cols, label_col, label_encoder)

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

    fit_methods = {
        "DecisionTree":        {"run": 1, "errorPlot": 0, "validationCurve": 0},
        "BoostedDecisionTree": {"run": 1, "errorPlot": 0, "validationCurve": 0},
        "NeuralNetworks":      {"run": 1, "errorPlot": 0, "validationCurve": 0},
        "SVM":                 {"run": 1, "errorPlot": 0, "validationCurve": 0},
        "KNN":                 {"run": 1, "errorPlot": 0, "validationCurve": 0},
    }

    n_classes = len(np.unique(y_test))

    # Next we will run training for each of the 5 classifiers
    for name in fit_methods:
        enable = fit_methods[name]

        # DecisionTree
        if name == "DecisionTree" and enable["run"]:
            classifier = fit_DecisionTree(X_train, y_train)
            y_pred = classifier.predict(X_test)
            print_class_count(n_classes, y_pred)
            print_testing_scores(name, y_test, y_pred, n_classes)

            if enable["errorPlot"]:
                plot_learning_curve(
                    f"{dataset_name}_{name}",
                    classifier,
                    X,
                    y
                )

            if enable["validationCurve"]:
                param_name = "max_depth"
                max_depth_range = np.arange(1, 11)
                plot_validation_curve(
                    f"{dataset_name}_{name}",
                    DecisionTreeClassifier(random_state=42),
                    X_train,
                    y_train,
                    param_name,
                    max_depth_range,
                )

                param_name = "max_leaf_nodes"
                max_depth_range = np.arange(1, 32)
                plot_validation_curve(
                    f"{dataset_name}_{name}",
                    DecisionTreeClassifier(random_state=42),
                    X_train,
                    y_train,
                    param_name,
                    max_depth_range,
                )

        # BoostedDecisionTree
        if name == "BoostedDecisionTree" and enable["run"]:
            classifier = fit_BoostedDecisionTree(X_train, y_train)
            y_pred = classifier.predict(X_test)
            print_class_count(n_classes, y_pred)
            print_testing_scores(name, y_test, y_pred, n_classes)

            if enable["errorPlot"]:
                plot_learning_curve(
                    f"{dataset_name}_{name}",
                    classifier,
                    X,
                    y
                )

            if enable["validationCurve"]:
                param_name = "n_estimators"
                param_range = np.arange(1, 201, 50)
                plot_validation_curve(
                    f"{dataset_name}_{name}",
                    GradientBoostingClassifier(random_state=42),
                    X_train,
                    y_train,
                    param_name,
                    param_range,
                )

                param_name = "learning_rate"
                param_range = np.arange(0.01, 0.3, 0.03)
                plot_validation_curve(
                    f"{dataset_name}_{name}",
                    GradientBoostingClassifier(random_state=42),
                    X_train,
                    y_train,
                    param_name,
                    param_range,
                )

        # NeuralNetworks
        if name == "NeuralNetworks" and enable["run"]:
            classifier = fit_NeuralNetworks(X_train, y_train)
            y_pred = classifier.predict(X_test)
            print_class_count(n_classes, y_pred)
            print_testing_scores(name, y_test, y_pred, n_classes)

            if enable["errorPlot"]:
                plot_learning_curve_nn(
                    f"{dataset_name}_{name}",
                    classifier,
                    X,
                    y
                )

            if enable["validationCurve"]:
                param_name = "hidden_layer_sizes"
                param_range = [(10,), (50,), (100,), (150,)]
                plot_validation_curve_nn(
                    f"{dataset_name}_{name}",
                    MLPClassifier(max_iter=200, random_state=42),
                    X_train,
                    y_train,
                    param_name,
                    param_range,
                )

                param_name = "alpha"
                param_range = [0.001, 0.01, 0.1, 0.2]
                plot_validation_curve(
                    f"{dataset_name}_{name}",
                    MLPClassifier(max_iter=200, random_state=42),
                    X_train,
                    y_train,
                    param_name,
                    param_range,
                )

        # SVM
        if name == "SVM" and enable["run"]:
            classifier = fit_SVM(X_train, y_train)
            y_pred = classifier.predict(X_test)

            # Print cross validation scores
            print_class_count(n_classes, y_test)
            print_cross_validation_scores(name, X_train, y_train, X_test, y_test)

            # Test run the prediction
            y_pred = classifier.predict(X_test)
            print_testing_scores(name, y_test, y_pred, n_classes)

            if enable["errorPlot"]:
                plot_learning_curve(
                    f"{dataset_name}_{name}",
                    classifier,
                    X,
                    y
                )

            if enable["validationCurve"]:
                # X_train_tiny, _, y_train_tiny, _ = train_test_split(X_train, y_train, test_size=0.9, random_state=42)
                param_name = "C"
                param_range = [0.01, 0.1, 1, 10, 100]
                plot_validation_curve(
                    f"{dataset_name}_{name}",
                    SVC(),
                    X_train,
                    y_train,
                    param_name,
                    param_range,
                )

                param_name = "gamma"
                param_range = [0.01, 0.1, 1, 10, 100]
                plot_validation_curve(
                    f"{dataset_name}_{name}",
                    SVC(),
                    X_train,
                    y_train,
                    param_name,
                    param_range,
                )

        # KNN
        if name == "KNN" and enable["run"]:
            classifier = KNeighborsClassifier(n_neighbors=5)

            # Print cross validation scores
            print_class_count(n_classes, y_test)
            print_cross_validation_scores(name, X_train, y_train, X_test, y_test)

            # Test run the prediction
            y_pred = classifier.predict(X_test)
            print_testing_scores(name, y_test, y_pred, n_classes)

            if enable["errorPlot"]:
                plot_learning_curve(
                    f"{dataset_name}_{name}",
                    classifier,
                    X,
                    y
                )

            if enable["validationCurve"]:
                param_name = "n_neighbors"
                param_range = np.arange(1, 20)
                plot_validation_curve(
                    f"{dataset_name}_{name}",
                    KNeighborsClassifier(),
                    X_train,
                    y_train,
                    param_name,
                    param_range,
                )

                param_name = "weights"
                param_range = ["uniform", "distance"]
                plot_validation_curve(
                    f"{dataset_name}_{name}",
                    KNeighborsClassifier(),
                    X_train,
                    y_train,
                    param_name,
                    param_range,
                )
