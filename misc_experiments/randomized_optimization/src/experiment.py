import sys
import mlrose_hiive as mlrose
import numpy as np
import matplotlib.pyplot as plt
import argparse
import time

# Helper files
import optimizer
import problem_queens as p1
import problem_knapsack as p2
import problem_mhi_classifier as p3


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--problem", help="Which problem to experiment with (1,2,3)")

    args = parser.parse_args()

    pName = args.problem

    # CONFIG
    optimization_methods = {
        "RHC": {"run": 1},
        "SA": {"run": 1},
        "GA": {"run": 1},
        "MIMIC": {"run": 1},
    }

    if pName == "8_queens":
        # Initialize custom fitness function object
        fitness_cust = mlrose.CustomFitness(p1.queens_max)  # custom fitness
        problem = mlrose.DiscreteOpt(
            length=8, fitness_fn=fitness_cust, maximize=True, max_val=8
        )
        # Define initial state
        init_state = np.array([0, 1, 2, 3, 4, 5, 6, 7])

    if pName == "knapsack":
        # weights, values, and max weight for the knapsack problem
        weights = [c["weight"] for c in p2.car_data]
        values = [c["price"] for c in p2.car_data]
        max_weight = 60000

        # Initialize custom fitness function object
        fitness = mlrose.CustomFitness(
            lambda x: p2.knapsack_fitness(x, weights, values, max_weight)
        )

        # Define optimization problem object
        problem = mlrose.DiscreteOpt(
            length=len(weights), fitness_fn=fitness, maximize=True, max_val=2
        )
        init_state = None

    if pName == "classifier_features":
        # Initialize custom fitness function object
        fitness_cust = mlrose.CustomFitness(p3.classifier_fitness)  # custom fitness
        problem = mlrose.DiscreteOpt(
            length=35, fitness_fn=fitness_cust, maximize=True, max_val=2
        )
        init_state = [1] + [0] * 34

    for aName in optimization_methods:
        enable = optimization_methods[aName]

        start_time = time.time()
        if aName == "RHC" and enable["run"]:
            # Solve problem using Randomized Hill Climbing
            (
                best_state,
                best_fitness,
                fitness_curve,
            ) = optimizer.optimize_RHC(problem, init_state)
            optimizer.plot_fitness_curve(aName, pName, fitness_curve)

        elif aName == "SA" and enable["run"]:
            # Solve problem using Simulated Annealing
            best_state, best_fitness, fitness_curve = optimizer.optimize_SA(
                problem, init_state
            )
            optimizer.plot_fitness_curve(aName, pName, fitness_curve)

        elif aName == "GA" and enable["run"]:
            # Solve problem using Genetic Algorithm
            best_state, best_fitness, fitness_curve = optimizer.optimize_GA(problem)
            optimizer.plot_fitness_curve(aName, pName, fitness_curve)

        elif aName == "MIMIC" and enable["run"]:
            # Solve problem using MIMIC
            (
                best_state,
                best_fitness,
                fitness_curve,
            ) = optimizer.optimize_MIMIC(problem)
            optimizer.plot_fitness_curve(aName, pName, fitness_curve)

        else:
            continue
        end_time = time.time()
        duration = end_time - start_time
        print(
            f"{aName} - Best State:",
            best_state,
            "Best Fitness:",
            best_fitness,
            "Time taken:",
            f"{duration:.3f} seconds",
        )
