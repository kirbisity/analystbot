import gymnasium as gym
import numpy as np
from bettermdptools.algorithms.rl import RL
from bettermdptools.utils.plots import Plots
# Project utilities
import plots as pl

if __name__ == "__main__":
    name = 'Frozen Lake'
    # Create the Frozen Lake environment
    render = False
    #frozen_lake = gym.make('FrozenLake8x8-v1', render_mode=None)
    frozen_lake = gym.make('FrozenLake-v1', map_name='8x8', is_slippery=True, render_mode='human' if render else None)

    # run QL
    Q, V, pi, Q_track, pi_track = RL(frozen_lake).q_learning(nS=None, nA=None, 
        convert_state_obs=lambda state: state, 
        gamma=.99, init_alpha=0.5, min_alpha=0.01, alpha_decay_ratio=0.5, 
        init_epsilon=1.0, min_epsilon=0.1, epsilon_decay_ratio=0.9, n_episodes=100000) 

    #plot state values
    size=(8,8)
    pl.save_grid_values_heat_map(V, f'{name} Q-learning State Values', size)
