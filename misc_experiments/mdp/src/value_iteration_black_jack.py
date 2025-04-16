import gymnasium as gym
import numpy as np
from bettermdptools.algorithms.planner import Planner
from bettermdptools.utils.plots import Plots
from bettermdptools.utils.blackjack_wrapper import BlackjackWrapper
from bettermdptools.utils.test_env import TestEnv
# Project utilities
import plots as pl


if __name__ == "__main__":
    name = 'Blackjack'
    # Create the environment
    render = False
    black_jack = BlackjackWrapper(gym.make('Blackjack-v1'))

    # run VI
    V, V_track, pi = Planner(black_jack.P).value_iteration()

    test_scores = TestEnv.test_env(env=black_jack, n_iters=100, render=False, pi=pi, user_input=False)
    print(f'{name} test_scores:', np.mean(test_scores))

    #plot state values
    pl.save_blackjack_heatmap(V, pi, f'{name} Value Iteration State Values')