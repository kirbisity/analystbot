import sys
import mlrose_hiive as mlrose
import numpy as np
import matplotlib.pyplot as plt
import argparse
import time
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.model_selection import train_test_split, cross_val_score, validation_curve
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)
import optimizer

# Helper files
import trainer


if __name__ == "__main__":
    pName = "NeuralNetworksTuning"
    name = "NeuralNetworks"
    filename = "data/credit_score_labelled.csv"
    label = "DEFAULT"
    test_size = 0.2
    df = trainer.read_data(filename)
    cols = [c for c in df.columns]

    features = [
        "CREDIT_SCORE",
        "INCOME",
        "SAVINGS",
        "DEBT",
        "R_CLOTHING_INCOME",
        "R_EDUCATION_INCOME",
        "R_ENTERTAINMENT_INCOME",
        "R_FINES_INCOME",
        "R_GAMBLING_INCOME",
        "R_GROCERIES_INCOME",
        "R_HEALTH_INCOME",
        "R_HOUSING_INCOME",
        "R_TAX_INCOME",
        "R_TRAVEL_INCOME",
        "R_UTILITIES_INCOME",
        "R_EXPENDITURE_INCOME",
    ]

    label_encoder = LabelEncoder()
    X, y = trainer.convert_dataset_to_xy(df, features, label, label_encoder)

    # Fill in null data to avoid errors
    X.fillna(X.mean(), inplace=True)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    # Scale the features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Preprocess the Data
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train the Neural Network using Randomized Optimization
    # Define the fitness function

    # CONFIG
    optimization_methods = {
        "backprop": {"run": 1, "validationCurve": 0},
        "RHC": {"run": 1, "validationCurve": 0},
        "SA": {"run": 1, "validationCurve": 0},
        "GA": {"run": 1, "validationCurve": 0},
    }
    max_iters = 1000
    max_attempt = 50

    for aName in optimization_methods:
        enable = optimization_methods[aName]

        start_time = time.time()
        if aName == "backprop" and enable["run"]:
            fitness = mlrose.NeuralNetwork(
                hidden_nodes=[100],
                activation="relu",
                algorithm="genetic_alg",
                max_iters=max_iters,
                bias=True,
                is_classifier=True,
                learning_rate=0.0001,
                early_stopping=True,
                clip_max=5,
                max_attempts=max_attempt,
                random_state=42,
                curve=True,
            )

        elif aName == "RHC" and enable["run"]:
            fitness = mlrose.NeuralNetwork(
                hidden_nodes=None,
                activation="relu",
                algorithm="random_hill_climb",
                max_iters=max_iters,
                bias=True,
                is_classifier=True,
                learning_rate=0.1,
                early_stopping=False,
                clip_max=10000000000.0,
                restarts=5,
                pop_size=200,
                mutation_prob=0.1,
                max_attempts=max_attempt,
                random_state=42,
                curve=True,
            )

        elif aName == "SA" and enable["run"]:
            schedule = mlrose.GeomDecay(init_temp=5, decay=0.99, min_temp=0.001)
            fitness = mlrose.NeuralNetwork(
                hidden_nodes=None,
                activation="relu",
                algorithm="simulated_annealing",
                max_iters=max_iters,
                bias=True,
                is_classifier=True,
                learning_rate=0.1,
                early_stopping=False,
                clip_max=10000000000.0,
                restarts=0,
                pop_size=200,
                mutation_prob=0.1,
                max_attempts=max_attempt,
                schedule=schedule,
                random_state=42,
                curve=True,
            )

        elif aName == "GA" and enable["run"]:
            fitness = mlrose.NeuralNetwork(
                hidden_nodes=None,
                activation="relu",
                algorithm="genetic_alg",
                max_iters=max_iters,
                bias=True,
                is_classifier=True,
                learning_rate=0.1,
                early_stopping=False,
                clip_max=10000000000.0,
                restarts=0,
                pop_size=180,
                mutation_prob=0.2,
                max_attempts=max_attempt,
                random_state=42,
                curve=True,
            )
        else:
            continue
        # Train the model
        fitness.fit(X_train_scaled, y_train)
        fitness_curve = fitness.fitness_curve
        optimizer.plot_fitness_curve(aName, pName, fitness_curve)

        end_time = time.time()
        duration = end_time - start_time

        # Step 4: Evaluate the Model
        # Make predictions
        y_pred = fitness.predict(X_test_scaled)
        print(sum(y_pred))

        # Calculate and print the accuracy
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="macro")
        recall = recall_score(y_test, y_pred, average="macro")
        f1 = f1_score(y_test, y_pred, average="macro")
        roc_auc = roc_auc_score(y_test, y_pred, average="macro", multi_class="ovr")

        print(f"{aName} Accuracy : {accuracy:.4f}")
        print(f"{aName} Precision: {precision:.4f}")
        print(f"{aName} Recall   : {recall:.4f}")
        print(f"{aName} F1 Score : {f1:.4f}")
        print(f"{aName} ROC-AUC  : {roc_auc:.4f}")

        print(f"{aName} Time taken:", f"{duration:.3f} seconds")

    for aName in optimization_methods:
        enable = optimization_methods[aName]

        if aName == "RHC" and enable["validationCurve"]:
            restarts_list = np.arange(25)
            val_accuracies = []
            for restarts in restarts_list:
                fitness = mlrose.NeuralNetwork(
                    hidden_nodes=None,
                    activation="relu",
                    algorithm="random_hill_climb",
                    max_iters=max_iters,
                    bias=True,
                    is_classifier=True,
                    learning_rate=0.1,
                    early_stopping=False,
                    clip_max=10000000000.0,
                    restarts=restarts,
                    pop_size=200,
                    mutation_prob=0.1,
                    max_attempts=max_attempt,
                    random_state=42,
                    curve=False,
                )
                fitness.fit(X_train_scaled, y_train)
                y_pred = fitness.predict(X_test_scaled)

                # Calculate and print the accuracy
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average="macro")
                recall = recall_score(y_test, y_pred, average="macro")
                f1 = f1_score(y_test, y_pred, average="macro")
                roc_auc = roc_auc_score(
                    y_test, y_pred, average="macro", multi_class="ovr"
                )
                val_accuracies.append(accuracy)
            plt.figure()
            plt.title(f"Validation Curve - {aName}")
            plt.xlabel("Number of Restarts")
            plt.ylabel("Validation Accuracy")
            plt.plot(restarts_list, val_accuracies, marker="o")
            plt.grid()
            plt.savefig(f"output/{aName}_validation_curve")
            plt.clf

        elif aName == "SA" and enable["validationCurve"]:
            init_temps = np.arange(0.1, 30, 0.5)
            val_accuracies = []
            for init_temp in init_temps:
                schedule = mlrose.GeomDecay(
                    init_temp=init_temp, decay=0.99, min_temp=0.001
                )
                fitness = mlrose.NeuralNetwork(
                    hidden_nodes=None,
                    activation="relu",
                    algorithm="simulated_annealing",
                    max_iters=max_iters,
                    bias=True,
                    is_classifier=True,
                    learning_rate=0.1,
                    early_stopping=False,
                    clip_max=10000000000.0,
                    restarts=0,
                    pop_size=200,
                    mutation_prob=0.1,
                    max_attempts=max_attempt,
                    schedule=schedule,
                    random_state=42,
                    curve=True,
                )
                fitness.fit(X_train_scaled, y_train)
                y_pred = fitness.predict(X_test_scaled)

                # Calculate and print the accuracy
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average="macro")
                recall = recall_score(y_test, y_pred, average="macro")
                f1 = f1_score(y_test, y_pred, average="macro")
                roc_auc = roc_auc_score(
                    y_test, y_pred, average="macro", multi_class="ovr"
                )
                val_accuracies.append(accuracy)
            plt.figure()
            plt.title(f"Validation Curve - {aName}")
            plt.xlabel("Schedule Temperature")
            plt.ylabel("Validation Accuracy")
            plt.plot(init_temps, val_accuracies, marker="o")
            plt.grid()
            plt.savefig(f"output/{aName}_validation_curve")
            plt.clf

        elif aName == "GA" and enable["validationCurve"]:
            mutation_probs = [0.01, 0.1, 0.2, 0.3, 0.4, 0.5]
            val_accuracies = []
            for mutation_prob in mutation_probs:
                fitness = mlrose.NeuralNetwork(
                    hidden_nodes=None,
                    activation="relu",
                    algorithm="genetic_alg",
                    max_iters=max_iters,
                    bias=True,
                    is_classifier=True,
                    learning_rate=0.1,
                    early_stopping=False,
                    clip_max=10000000000.0,
                    restarts=0,
                    pop_size=200,
                    mutation_prob=mutation_prob,
                    max_attempts=max_attempt,
                    random_state=42,
                    curve=True,
                )
                fitness.fit(X_train_scaled, y_train)
                y_pred = fitness.predict(X_test_scaled)
                # Calculate and print the accuracy
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average="macro")
                recall = recall_score(y_test, y_pred, average="macro")
                f1 = f1_score(y_test, y_pred, average="macro")
                roc_auc = roc_auc_score(
                    y_test, y_pred, average="macro", multi_class="ovr"
                )
                val_accuracies.append(accuracy)
            plt.figure()
            plt.title(f"Validation Curve - {aName}")
            plt.xlabel("Mutation probabilities")
            plt.ylabel("Validation Accuracy")
            plt.plot(mutation_probs, val_accuracies, marker="o")
            plt.grid()
            plt.savefig(f"output/{aName}_validation_curve_mutation_prob")
            plt.clf
            """
            pop_sizes = np.arange(20, 400, 20)
            val_accuracies = []
            for pop_size in pop_sizes:
                fitness = mlrose.NeuralNetwork(
                    hidden_nodes=None,
                    activation="relu",
                    algorithm="genetic_alg",
                    max_iters=max_iters,
                    bias=True,
                    is_classifier=True,
                    learning_rate=0.1,
                    early_stopping=False,
                    clip_max=10000000000.0,
                    restarts=0,
                    pop_size=pop_size,
                    mutation_prob=0.1,
                    max_attempts=max_attempt,
                    random_state=42,
                    curve=True,
                )
                fitness.fit(X_train_scaled, y_train)
                y_pred = fitness.predict(X_test_scaled)

                # Calculate and print the accuracy
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average="macro")
                recall = recall_score(y_test, y_pred, average="macro")
                f1 = f1_score(y_test, y_pred, average="macro")
                roc_auc = roc_auc_score(y_test, y_pred, average="macro", multi_class="ovr")
                val_accuracies.append(accuracy)
            plt.figure()
            plt.title(f"Validation Curve - {aName}")
            plt.xlabel("Size of the population")
            plt.ylabel("Validation Accuracy")
            plt.plot(pop_sizes, val_accuracies, marker='o')
            plt.grid()
            plt.savefig(f"output/{aName}_validation_curve")
            plt.clf
            """
        else:
            continue
