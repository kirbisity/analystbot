import gymnasium as gym
import numpy as np
from bettermdptools.algorithms.planner import Planner
from bettermdptools.utils.plots import Plots
from bettermdptools.utils.test_env import TestEnv
# Project utilities
import plots as pl

if __name__ == "__main__":
    name = 'Frozen Lake'
    # Create the Frozen Lake environment
    render = False
    #frozen_lake = gym.make('FrozenLake8x8-v1', render_mode=None)
    frozen_lake = gym.make('FrozenLake-v1', map_name='8x8', is_slippery=True, render_mode='human' if render else None)

    # run VI
    V, V_track, pi = Planner(frozen_lake.P).value_iteration(gamma=1.0, n_iters=1000, theta=1e-10)

    test_scores = TestEnv.test_env(env=frozen_lake, n_iters=100, render=False, pi=pi, user_input=False)
    print(f'{name} test_scores:', np.mean(test_scores))

    #plot state values
    size=(8,8)
    pl.save_grid_values_heat_map(V, f'{name} Value Iteration State Values', size)
