import numpy as np
import gymnasium as gym
from gymnasium.envs.toy_text.frozen_lake import generate_random_map
from bettermdptools.algorithms.planner import Planner
from bettermdptools.utils.plots import Plots
from bettermdptools.utils.test_env import TestEnv
from bettermdptools.utils.blackjack_wrapper import BlackjackWrapper
from bettermdptools.algorithms.rl import RL
import time
import math
import random
import plots as pl
import custom_frozen_lake

# register custom problems
from gymnasium.envs.registration import register
register(
    id='custom_frozen_lake/CustomFrozenLake',
    entry_point='custom_frozen_lake:CustomFrozenLakeEnv',
    max_episode_steps=300,
)

def runValueIteration(env_in, name_in):
    theta = 1e-4
    # run VI
    V, V_track, pi = Planner(env_in.P).value_iteration(gamma=1.0, n_iters=1000, theta=theta)
    test_scores = TestEnv.test_env(env=env_in, n_iters=100, render=False, pi=pi, user_input=False)
    print(f'{name_in} test scores:', np.mean(test_scores))
    return V, V_track, pi


def runPolicyIteration(env_in, name_in):
    theta = 1e-4
    # run PI
    V, V_track, pi = Planner(env_in.P).policy_iteration(gamma=1.0, n_iters=1000, theta=theta)
    test_scores = TestEnv.test_env(env=env_in, n_iters=100, render=False, pi=pi, user_input=False)
    print(f'{name_in} test scores:', np.mean(test_scores))
    return V, V_track, pi


def runQLearning(env_in, name_in):
    Q, V, pi, Q_track, pi_track = RL(env_in).q_learning(nS=None, nA=None, 
        convert_state_obs=lambda state: state, 
        gamma=.99, init_alpha=0.5, min_alpha=0.01, alpha_decay_ratio=0.5, 
        init_epsilon=1.0, min_epsilon=0.1, epsilon_decay_ratio=0.9999, n_episodes=100000)
    return V, Q_track, pi


def makeFrozenLake():
    # Create the Frozen Lake environment
    custom = True
    #frozen_lake = gym.make('FrozenLake8x8-v1', render_mode=None)
    np.random.seed(16)
    if (custom):
        frozen_lake = gym.make(
            'custom_frozen_lake/CustomFrozenLake',
            desc=generate_random_map(size=16), is_slippery=True, render_mode=None)
    else:
        frozen_lake = gym.make('FrozenLake-v1', map_name='4x4', is_slippery=True, render_mode='human')
        #frozen_lake = gym.make('FrozenLake-v1', map_name='4x4', is_slippery=True, render_mode='human')

    return frozen_lake


def makeBlackJack():
    black_jack = BlackjackWrapper(gym.make('Blackjack-v1'))
    return black_jack


def plotFrozenLakePolicy(V_in, pi_in, name_in):
    size = (int(math.sqrt(len(V_in))), int(math.sqrt(len(V_in))))
    pl.save_grid_values_heat_map(V_in, f'{name_in} State Values', size)
    pl.save_grid_values_actions(V_in, pi_in, f'{name_in} Actions', size)


def plotBlackJackPolicy(V_in, pi_in, name_in):
    pl.save_blackjack_heatmap(V_in, pi_in, f'{name_in} Actions')


def plotConvergence(V_track_in, name_in):
    mins = []
    maxs = []
    means = []

    for V_it in V_track_in:
        min_it = np.min(V_it)
        max_it = np.max(V_it)
        mean_it = np.mean(V_it)

        if mean_it != 0:
            mins.append(min_it)
            maxs.append(max_it)
            means.append(mean_it)


    pl.save_mean_value_iteration_graph(mins, maxs, means, f'{name_in} Value vs Iteration')
    print(f"Converged in {len(means)} iterations")



if __name__ == "__main__":

    fl_env = makeFrozenLake()
    bj_env = makeBlackJack()

    runs = [
        ('Frozen Lake Value Iteration', fl_env, plotFrozenLakePolicy, runValueIteration),
        ('Frozen Lake Policy Iteration', fl_env, plotFrozenLakePolicy, runPolicyIteration),
        ('Frozen Lake Q Learning', fl_env, plotFrozenLakePolicy, runQLearning),
        ('Blackjack Value Iteration', bj_env, plotBlackJackPolicy, runValueIteration),
        ('Blackjack Policy Iteration', bj_env, plotBlackJackPolicy, runPolicyIteration),
        ('Blackjack Q Learning', bj_env, plotBlackJackPolicy, runQLearning),
    ]

    times = [] # Test result messages
    meanVs = []

    for name, env, plotPolicy, runfunc in runs:

        start_time = time.perf_counter()
        V, V_track, pi = runfunc(env, name)
        end_time = time.perf_counter()
        print(f'{name} finished in {end_time - start_time:.4f} seconds')
        times.append(f'{end_time - start_time:.4f}')
        meanVs.append(f'{np.mean(V):.4f}')

        plotConvergence(V_track, name)
        #plot state values
        plotPolicy(V, pi, name)

    print(' '.join(times))
    print(' '.join(meanVs))
        
