import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime as dt
from TheoreticallyOptimalStrategy import testPolicy
from marketsimcode import compute_portvals, get_data
from indicators import bollinger_bands, rsi, roc, stochastic, percentage_price_oscillator

def compute_stats(portvals):
    cum_ret = (portvals[-1] / portvals[0]) - 1
    avg_daily_ret = portvals.pct_change().dropna().mean()
    std_daily_ret = portvals.pct_change().dropna().std()
    sharpe_ratio = 252**0.5 * avg_daily_ret / std_daily_ret
    return cum_ret, avg_daily_ret, std_daily_ret, sharpe_ratio

if __name__ == '__main__':
    symbol = 'JPM'
    sd = dt.datetime(2008,1,1)
    ed = dt.datetime(2009,12,31)
    sv = 100000

    # Get benchmark data
    dates = pd.date_range(sd, ed)
    prices = get_data([symbol], dates)
    benchmark = prices / prices.iloc[0]

    # Get TOP
    orders_df = testPolicy(symbol, sd, ed, sv)
    portvals = compute_portvals(orders_df, sv)

    # Normalize portfolio
    portvals_normalized = portvals / portvals.iloc[0]

    # Compute statistic
    benchmark_cum_ret, benchmark_avg_daily_ret, benchmark_std_daily_ret, benchmark_sharpe_ratio = compute_stats(benchmark[symbol])
    top_cum_ret, top_avg_daily_ret, top_std_daily_ret, top_sharpe_ratio = compute_stats(portvals['Portval'])

    # Print statistics
    print(f'Cumulative Return of Benchmark: {benchmark_cum_ret:.6f}')
    print(f'Mean Daily Return of Benchmark: {benchmark_avg_daily_ret:.6f}')
    print(f'Std Daily Return of Benchmark: {benchmark_std_daily_ret:.6f}')
    print(f'Sharpe Ratio of Benchmark: {benchmark_sharpe_ratio:.6f}')
    print(f'Cumulative Return of Portfolio: {top_cum_ret:.6f}')
    print(f'Mean Daily Return of Portfolio: {top_avg_daily_ret:.6f}')
    print(f'Std Daily Return of Portfolio: {top_std_daily_ret:.6f}')
    print(f'Sharpe Ratio of Portfolio: {top_sharpe_ratio:.6f}')

    plt.figure(figsize=(10, 6))
    plt.plot(benchmark.index, benchmark[symbol], label='Benchmark', color='purple')
    plt.plot(portvals_normalized.index, portvals_normalized['Portval'], label='Theoretically Optimal Portfolio (TOP)', color='red')
    plt.title('Theoretically Optimal Portfolio (TOP) vs Benchmark')
    plt.xlabel('Date')
    plt.ylabel('Normalized Value')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'figure1.png')
    plt.clf

    bb_value = bollinger_bands(prices[symbol])

    rsi_values = rsi(prices[symbol])

    roc_values = roc(prices[symbol])

    k_percent = stochastic(prices[symbol])

    ppo_values = percentage_price_oscillator(prices[symbol])
