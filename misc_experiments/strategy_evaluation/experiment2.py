import datetime as dt
import random
import numpy as np
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import pandas as pd
from util import get_data, plot_data
import matplotlib.pyplot as plt

from ManualStrategy import ManualStrategy
from StrategyLearner import StrategyLearner
from experiment1 import compute_portvals, compute_stats

def experiment_2():
    in_sample_sd = dt.datetime(2008, 1, 1)
    in_sample_ed = dt.datetime(2009, 12, 31)

    impacts = [0.0, 0.005, 0.01]
    metrics = {'Cumulative Return': [], 'Standard Deviation of Daily Returns': []}

    for impact in impacts:
        sl = StrategyLearner(impact=impact)
        sl.add_evidence(symbol='JPM', sd=in_sample_sd, ed=in_sample_ed)
        trades = sl.testPolicy(symbol='JPM', sd=in_sample_sd, ed=in_sample_ed)

        portvals = compute_portvals(trades)
        portvals = portvals / portvals.iloc[0]  # Normalize to 1.0 at the start

        cum_ret, avg_daily_ret, std_daily_ret = compute_stats(portvals)
        metrics['Cumulative Return'].append(cum_ret)
        metrics['Standard Deviation of Daily Returns'].append(std_daily_ret)

        plt.figure(figsize=(12, 6))
        plt.plot(portvals.index, portvals, label=f'Impact = {impact}')
        plt.title(f'In-sample Performance with Impact = {impact}')
        plt.xlabel('Date')
        plt.ylabel('Normalized Portfolio Value')
        plt.legend()
        plt.savefig(f'in_sample_performance_impact_{impact}.png')
        plt.close()

    # Generate summary chart
    x_labels = [f'Impact = {impact}' for impact in impacts]

    plt.figure(figsize=(12, 6))
    plt.bar(x_labels, metrics['Cumulative Return'], color='blue', alpha=0.7, label='Cumulative Return')
    plt.ylabel('Cumulative Return')
    plt.title('Cumulative Return for Different Impact Values')
    plt.savefig('cumulative_return_impact.png')
    plt.close()

    plt.figure(figsize=(12, 6))
    plt.bar(x_labels, metrics['Standard Deviation of Daily Returns'], color='orange', alpha=0.7, label='Std Dev of Daily Returns')
    plt.ylabel('Standard Deviation of Daily Returns')
    plt.title('Standard Deviation of Daily Returns for Different Impact Values')
    plt.savefig('std_daily_return_impact.png')
    plt.close()

def author():
    return 'anonymous'

def study_group():
    return 'anonymous'

if __name__ == '__main__':
    experiment_2()