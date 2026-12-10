""""""
"""Assess a betting strategy.

Copyright 2018, Georgia Institute of Technology (Georgia Tech)
Atlanta, Georgia 30332
All Rights Reserved

Template code for CS 4646/7646

Georgia Tech asserts copyright ownership of this template and all derivative
works, including solutions to the projects assigned in this course. Students
and other users of this template code are advised not to share it with others
or to make it available on publicly viewable websites including repositories
such as github and gitlab.  This copyright statement should not be removed
or edited.

We do grant permission to share solutions privately with non-students such
as potential employers. However, sharing with other current or future
students of CS 7646 is prohibited and subject to being investigated as a
GT honor code violation.

-----do not edit anything above this line---

Student Name: Tucker Balch (replace with your name)
GT User ID: anonymous (replace with your User ID)
GT ID: 903541777 (replace with your GT ID)
"""

import numpy as np
import matplotlib.pyplot as plt

def study_group():
    return "anonymous"


def author():
    """
    :return: The GT username of the student
    :rtype: str
    """
    return "anonymous"


def gtid():
    """
    :return: The GT ID of the student
    :rtype: int
    """
    return 903541777


def get_spin_result(win_prob):
    """
    Given a win probability between 0 and 1, the function returns whether the probability will result in a win.

    :param win_prob: The probability of winning
    :type win_prob: float
    :return: The result of the spin.
    :rtype: bool
    """
    result = False
    if np.random.random() <= win_prob:
        result = True
    return result


def test_code():
    """
    Method to test your code
    """
    win_prob = 0.60  # set appropriately to the probability of a win
    np.random.seed(gtid())  # do this only once
    print(get_spin_result(win_prob))  # test the roulette spin
    # add your code here to implement the experiments
    episode_winnings = 0

    while episode_winnings < 80:
        won = False
        bet_amount = 1
        while not won:
            won = get_spin_result(win_prob)
            if won:
                episode_winnings += bet_amount
            else:
                episode_winnings -= bet_amount
                bet_amount *= 2
    print(episode_winnings)


def experiement1(win_prob, num_episodes, target_winnings, num_bets_per_episode):
    all_episodes_winnings = []

    for episode in range(num_episodes):
        episode_winnings = 0
        episode_winnings_list = []
        
        for _ in range(num_bets_per_episode):
            won = False
            bet_amount = 1
            
            while not won and episode_winnings < target_winnings:
                won = get_spin_result(win_prob)
                if won:
                    episode_winnings += bet_amount
                else:
                    episode_winnings -= bet_amount
                    bet_amount *= 2
                episode_winnings_list.append(episode_winnings)

            if episode_winnings >= target_winnings:
                break

        all_episodes_winnings.append(episode_winnings_list[:num_bets_per_episode])
    return all_episodes_winnings


def figure1():
    win_prob = 18/38.  # set appropriately to the probability of a win
    np.random.seed(gtid())  # do this only once
    num_episodes = 10
    target_winnings = 80
    num_bets_per_episode = 1000

    all_episodes_winnings = experiement1(win_prob, num_episodes, target_winnings, num_bets_per_episode)

    # Plotting the results
    plt.figure(figsize=(12, 8))
    for episode_winnings in all_episodes_winnings:
        plt.plot(episode_winnings)

    plt.xlabel('Number of Bets')
    plt.ylabel('Winnings')
    plt.ylim(-256, 100)
    plt.xlim(0, 300)
    plt.title('Monte Carlo Simulation of Betting Strategy')
    plt.legend([f'Episode {i+1}' for i in range(num_episodes)])
    plt.grid(True)
    plt.savefig(f'images/figure1.png')
    plt.clf


def figure2():
    win_prob = 18/38.  # set appropriately to the probability of a win
    np.random.seed(gtid())  # do this only once
    num_episodes = 1000
    target_winnings = 80
    num_bets_per_episode = 1000

    all_episodes_winnings = experiement1(win_prob, num_episodes, target_winnings, num_bets_per_episode)

    winnings_array = np.array([np.pad(episode, (0, num_bets_per_episode - len(episode)), 'constant', constant_values=episode[-1]) for episode in all_episodes_winnings])

    # Calculate mean and standard deviation for each bet round
    mean_winnings = np.mean(winnings_array, axis=0)
    std_winnings = np.std(winnings_array, axis=0)

    # Plotting the results
    plt.figure(figsize=(12, 8))
    plt.plot(mean_winnings, label='Mean Winnings')
    plt.plot(mean_winnings + std_winnings, label='Mean + 1 Std Dev', linestyle='--')
    plt.plot(mean_winnings - std_winnings, label='Mean - 1 Std Dev', linestyle='--')
    plt.xlabel('Number of Bets')
    plt.ylabel('Winnings')
    plt.ylim(-256, 100)
    plt.xlim(0, 300)
    plt.title('Mean Winnings with Standard Deviation (1000 Episodes)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'images/figure2.png')
    plt.clf


def figure3():
    win_prob = 18/38.  # set appropriately to the probability of a win
    np.random.seed(gtid())  # do this only once
    num_episodes = 1000
    target_winnings = 80
    num_bets_per_episode = 1000

    all_episodes_winnings = experiement1(win_prob, num_episodes, target_winnings, num_bets_per_episode)

    winnings_array = np.array([np.pad(episode, (0, num_bets_per_episode - len(episode)), 'constant', constant_values=episode[-1]) for episode in all_episodes_winnings])

    std_winnings = np.std(winnings_array, axis=0)
    median_winnings = np.median(winnings_array, axis=0)
    # Plotting the median results
    plt.figure(figsize=(12, 8))
    plt.plot(median_winnings, label='Median Winnings', color='green')
    plt.plot(median_winnings + std_winnings, label='Median + 1 Std Dev', linestyle='--', color='orange')
    plt.plot(median_winnings - std_winnings, label='Median - 1 Std Dev', linestyle='--', color='red')
    plt.xlabel('Number of Bets')
    plt.ylabel('Winnings')
    plt.ylim(-256, 100)
    plt.xlim(0, 300)
    plt.title('Median Winnings with Standard Deviation (1000 Episodes)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'images/figure3.png')
    plt.clf


def experiement2(win_prob, num_episodes, target_winnings, bankroll_limit, num_bets_per_episode):
    all_episodes_winnings = []

    for episode in range(num_episodes):
        episode_winnings = 0
        episode_winnings_list = []
        
        for _ in range(num_bets_per_episode):
            if episode_winnings <= -bankroll_limit:
                episode_winnings_list.append(-bankroll_limit)
                continue
            
            won = False
            bet_amount = 1
            
            while not won and episode_winnings < target_winnings and episode_winnings > -bankroll_limit:
                if bet_amount > bankroll_limit + episode_winnings:
                    bet_amount = bankroll_limit + episode_winnings
                
                won = get_spin_result(win_prob)
                if won:
                    episode_winnings += bet_amount
                else:
                    episode_winnings -= bet_amount
                    bet_amount *= 2
                
                episode_winnings_list.append(episode_winnings)

            if episode_winnings >= target_winnings or episode_winnings <= -bankroll_limit:
                break

        episode_winnings_list.extend([episode_winnings] * (num_bets_per_episode - len(episode_winnings_list)))
        all_episodes_winnings.append(episode_winnings_list)
    return all_episodes_winnings


def figure4():
    win_prob = 18/38.  # set appropriately to the probability of a win
    np.random.seed(gtid())  # do this only once
    num_episodes = 1000
    target_winnings = 80
    bankroll_limit = 256
    num_bets_per_episode = 1000

    all_episodes_winnings = experiement2(win_prob, num_episodes, target_winnings, bankroll_limit, num_bets_per_episode)

    winnings_array = np.array(all_episodes_winnings)
    mean_winnings = np.mean(winnings_array, axis=0)
    std_winnings = np.std(winnings_array, axis=0)

    # Plotting the results
    plt.figure(figsize=(12, 8))
    plt.plot(mean_winnings, label='Mean Winnings')
    plt.plot(mean_winnings + std_winnings, label='Mean + 1 Std Dev', linestyle='--')
    plt.plot(mean_winnings - std_winnings, label='Mean - 1 Std Dev', linestyle='--')
    plt.xlabel('Number of Bets')
    plt.ylabel('Winnings')
    plt.ylim(-256, 100)
    plt.xlim(0, 300)
    plt.title('Mean Winnings with Standard Deviation (1000 Episodes)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'images/figure4.png')
    plt.clf


def figure5():
    win_prob = 18/38.  # set appropriately to the probability of a win
    np.random.seed(gtid())  # do this only once
    num_episodes = 1000
    target_winnings = 80
    bankroll_limit = 256
    num_bets_per_episode = 1000

    all_episodes_winnings = experiement2(win_prob, num_episodes, target_winnings, bankroll_limit, num_bets_per_episode)

    winnings_array = np.array(all_episodes_winnings)
    std_winnings = np.std(winnings_array, axis=0)
    median_winnings = np.median(winnings_array, axis=0)

    # Plotting the median results
    plt.figure(figsize=(12, 8))
    plt.plot(median_winnings, label='Median Winnings', color='green')
    plt.plot(median_winnings + std_winnings, label='Median + 1 Std Dev', linestyle='--', color='orange')
    plt.plot(median_winnings - std_winnings, label='Median - 1 Std Dev', linestyle='--', color='red')
    plt.xlabel('Number of Bets')
    plt.ylabel('Winnings')
    plt.ylim(-256, 100)
    plt.xlim(0, 300)
    plt.title('Median Winnings with Standard Deviation (1000 Episodes)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'images/figure5.png')
    plt.clf


def question1():
    win_prob = 18/38.  # set appropriately to the probability of a win
    np.random.seed(gtid())  # do this only once
    num_episodes = 1000
    target_winnings = 80
    num_bets_per_episode = 1000

    all_episodes_winnings = experiement1(win_prob, num_episodes, target_winnings, num_bets_per_episode)
    all_results = [max(i) for i in all_episodes_winnings]
    print(all_results)


def question4():
    win_prob = 18/38.  # set appropriately to the probability of a win
    np.random.seed(gtid())  # do this only once
    num_episodes = 1000
    target_winnings = 80
    bankroll_limit = 256
    num_bets_per_episode = 1000

    all_episodes_winnings = experiement2(win_prob, num_episodes, target_winnings, bankroll_limit, num_bets_per_episode)
    all_results = [max(i) for i in all_episodes_winnings]
    all_winnings = [i for i in all_results if i == 80]
    print(sum(all_results) / len(all_results) )
    print(len(all_winnings))
    print(len(all_winnings) / len(all_results) )


if __name__ == "__main__":
    #test_code()
    figure1()
    figure2()
    figure3()
    figure4()
    figure5()
    #question1()
    question4()
