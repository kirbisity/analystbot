import mlrose_hiive as mlrose
import numpy as np
import matplotlib.pyplot as plt


def optimize_RHC(problem_in, init_state_in):
    # Solve problem using Randomized Hill Climbing
    best_state_rhc, best_fitness_rhc, fitness_curve = mlrose.random_hill_climb(
        problem_in,
        max_attempts=10,
        max_iters=20,
        init_state=init_state_in,
        curve=True,
        random_state=42,
    )
    return best_state_rhc, best_fitness_rhc, fitness_curve


def optimize_SA(problem_in, init_state_in):
    # Solve problem using Simulated Annealing
    # Define decay schedule
    schedule = mlrose.ExpDecay()
    best_state_sa, best_fitness_sa, fitness_curve = mlrose.simulated_annealing(
        problem_in,
        schedule=schedule,
        max_attempts=10,
        max_iters=20,
        init_state=init_state_in,
        curve=True,
        random_state=42,
    )
    return best_state_sa, best_fitness_sa, fitness_curve


def optimize_GA(problem_in):
    # Solve problem using Genetic Algorithm
    best_state_ga, best_fitness_ga, fitness_curve = mlrose.genetic_alg(
        problem_in, max_attempts=10, max_iters=20, curve=True, random_state=42
    )
    return best_state_ga, best_fitness_ga, fitness_curve


def optimize_MIMIC(problem_in):
    # Solve problem using MIMIC
    best_state_mimic, best_fitness_mimic, fitness_curve = mlrose.mimic(
        problem_in, max_attempts=10, max_iters=20, curve=True, random_state=42
    )
    return best_state_mimic, best_fitness_mimic, fitness_curve


def plot_fitness_curve(name, problem, fitness_curve):
    plt.figure()
    plt.title(f"{name} Fitness Curve for {problem} Problem")
    plt.xlabel("Iterations")
    plt.ylabel("Fitness")
    plt.plot(fitness_curve[:, 0], label="Fitness")
    plt.legend(loc="best")
    plt.savefig(f"output/{problem}_{name}_fitness_curve")
    plt.clf
