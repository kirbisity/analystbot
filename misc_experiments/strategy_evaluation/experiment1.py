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


def compute_portvals(trades, start_val=100000, impact=0.0, commission=0.0):
    orders_df = trades.copy()
    orders_df.sort_index(inplace=True)
    start_date = orders_df.index.min()
    end_date = orders_df.index.max()
    symbols = orders_df.columns

    prices = get_data(symbols, pd.date_range(start_date, end_date))
    prices = prices[[s for s in symbols if s != 'SPY']]  # remove SPY

    dates = pd.date_range(start_date, end_date)
    prices = get_data(symbols, dates)
    prices['Cash'] = 1.0  # Add a column for cash

    # initialize holdings of stock and cash
    holdings = pd.DataFrame(0, index=prices.index, columns=symbols)
    cash = pd.Series(0, index=prices.index)
    if (cash.size > 0):
        cash[0] = start_val

    # Process orders
    for date, order in orders_df.iterrows():
        for symbol in symbols:
            if order[symbol] != 0:
                shares = order[symbol]
                price = prices.at[date, symbol]
                cost = shares * price
                holdings.at[date, symbol] += shares
                cash.at[date] -= cost

    # Propagate holdings and cash values forward
    holdings = holdings.cumsum()
    cash = cash.cumsum()

    # Calculate portfolio value
    potvals = holdings.mul(prices[symbols], axis=0).sum(axis=1) + cash

    potvals = pd.DataFrame(potvals, columns=['Portval'])
    return potvals


def compute_stats(portvals):
    daily_rets = portvals.pct_change().dropna()
    cum_ret = (portvals.iloc[-1] / portvals.iloc[0]) - 1
    avg_daily_ret = daily_rets.mean()
    std_daily_ret = daily_rets.std()
    return cum_ret.item(), avg_daily_ret.item(), std_daily_ret.item()


def plot_performance(name, in_sample, benchmark_in, long_entries, short_entries):
    plt.figure(figsize=(12, 6))
    plt.plot(in_sample.index, in_sample, color='red', label='Manual Strategy')
    plt.plot(benchmark_in.index, benchmark_in, color='purple', label='Benchmark')
    plt.title(f'{name}')
    plt.xlabel('Date')
    plt.ylabel('Normalized Value')

    plt.title(f'{name}')
    for date in long_entries:
        plt.axvline(date, color='blue', linestyle='--')
    for date in short_entries:
        plt.axvline(date, color='black', linestyle='--')

    plt.legend()
    plt.grid(True)
    plt.savefig(f'{name}.png')
    plt.clf


def run_plots(learner, symbol, in_sd, in_ed, out_sd, out_ed):
    # In-sample
    learner.add_evidence(symbol=symbol, sd=in_sd, ed=in_ed)
    trades_in = learner.testPolicy(symbol=symbol, sd=in_sd, ed=in_ed)

    portvals_in = compute_portvals(trades_in, commission=9.95, impact=0.005)
    benchtrade_in = pd.DataFrame({symbol: 0}, index=trades_in.index).copy()
    benchtrade_in.values[0, :] = 1000
    benchvals_in = compute_portvals(benchtrade_in, commission=9.95, impact=0.005)
    # Out-of-sample
    trades_out = learner.testPolicy(symbol=symbol, sd=out_sd, ed=out_ed)
    portvals_out = compute_portvals(trades_out, commission=9.95, impact=0.005)
    benchtrade_out = pd.DataFrame({symbol: 0}, index=trades_out.index)
    benchtrade_out.values[0, :] = 1000
    benchvals_out = compute_portvals(benchtrade_out, commission=9.95, impact=0.005)

    # Normalize
    portvals_in = portvals_in / portvals_in.iloc[0]
    benchvals_in = benchvals_in / benchvals_in.iloc[0]
    portvals_out = portvals_out / portvals_out.iloc[0]
    benchvals_out = benchvals_out / benchvals_out.iloc[0]

    # Long and short entry points
    long_entries_in = trades_in[trades_in[symbol] > 0].index
    short_entries_in = trades_in[trades_in[symbol] < 0].index
    long_entries_out = trades_out[trades_out[symbol] > 0].index
    short_entries_out = trades_out[trades_out[symbol] < 0].index

    # Plot performance
    plot_performance('In_Manual', portvals_in, benchvals_in, long_entries_in, short_entries_in)
    plot_performance('Out_Manual', portvals_out, benchvals_out, long_entries_out, short_entries_out)

    # Compute and print statistics
    cum_ret_in, avg_daily_ret_in, std_daily_ret_in = compute_stats(portvals_in)
    cum_ret_out, avg_daily_ret_out, std_daily_ret_out = compute_stats(portvals_out)
    cum_ret_bench_in, avg_daily_ret_bench_in, std_daily_ret_bench_in = compute_stats(benchvals_in)
    cum_ret_bench_out, avg_daily_ret_bench_out, std_daily_ret_bench_out = compute_stats(benchvals_out)

    print(f"{'':<20}{'In-sample Manual':<20}{'In-sample Benchmark':<20}{'Out-sample Manual':<20}{'Out-sample Benchmark':<20}")
    print(f"{'Cumulative Return':<20}{cum_ret_in:<20.6f}{cum_ret_bench_in:<20.6f}{cum_ret_out:<20.6f}{cum_ret_bench_out:<20.6f}")
    print(f"{'Mean Daily Return':<20}{avg_daily_ret_in:<20.6f}{avg_daily_ret_bench_in:<20.6f}{avg_daily_ret_out:<20.6f}{avg_daily_ret_bench_out:<20.6f}")
    print(f"{'STDEV Daily Return':<20}{std_daily_ret_in:<20.6f}{std_daily_ret_bench_in:<20.6f}{std_daily_ret_out:<20.6f}{std_daily_ret_bench_out:<20.6f}")


def experiment_0():
    ms = ManualStrategy(commission=9.95, impact=0.005)
    sl = StrategyLearner(commission=9.95, impact=0.005)

    in_sd = dt.datetime(2008, 1, 1)
    in_ed = dt.datetime(2009, 12, 31)
    out_sd = dt.datetime(2010, 1, 1)
    out_ed = dt.datetime(2011, 12, 31)

    symbol = 'JPM'
    run_plots(ms, symbol, in_sd, in_ed, out_sd, out_ed)


def experiment_1():
    symbol = 'JPM'
    in_sd = dt.datetime(2008, 1, 1)
    in_ed = dt.datetime(2009, 12, 31)
    out_sd = dt.datetime(2010, 1, 1)
    out_ed = dt.datetime(2011, 12, 31)

    ms = ManualStrategy(commission=9.95, impact=0.005)
    sl = StrategyLearner(commission=9.95, impact=0.005)

    # In-sample
    ms_trades_in = ms.testPolicy(symbol=symbol, sd=in_sd, ed=in_ed)
    sl.add_evidence(symbol=symbol, sd=in_sd, ed=in_ed)
    sl_trades_in = sl.testPolicy(symbol=symbol, sd=in_sd, ed=in_ed)

    ms_portvals_in = compute_portvals(ms_trades_in, commission=9.95, impact=0.005)
    sl_portvals_in = compute_portvals(sl_trades_in, commission=9.95, impact=0.005)
    benchtrade_in = pd.DataFrame({symbol: 0}, index=ms_trades_in.index).copy()
    benchtrade_in.values[0, :] = 1000
    benchmark_in = compute_portvals(benchtrade_in, commission=9.95, impact=0.005)

    ms_portvals_in = ms_portvals_in / ms_portvals_in.iloc[0]
    sl_portvals_in = sl_portvals_in / sl_portvals_in.iloc[0]
    benchmark_in = benchmark_in / benchmark_in.iloc[0]


    plt.figure(figsize=(12, 6))
    plt.plot(ms_portvals_in.index, ms_portvals_in, color='red', label='Manual Strategy')
    plt.plot(sl_portvals_in.index, sl_portvals_in, color='blue', label='Strategy Learner')
    plt.plot(benchmark_in.index, benchmark_in, color='purple', label='Benchmark')
    plt.title('In-sample Performance')
    plt.legend()
    plt.savefig('in_performance.png')
    plt.clf 

    # Out-of-sample
    ms_trades_out = ms.testPolicy(symbol=symbol, sd=out_sd, ed=out_ed)
    sl_trades_out = sl.testPolicy(symbol=symbol, sd=out_sd, ed=out_ed)

    ms_portvals_out = compute_portvals(ms_trades_out, commission=9.95, impact=0.005)
    sl_portvals_out = compute_portvals(sl_trades_out, commission=9.95, impact=0.005)
    benchtrade_out = pd.DataFrame({symbol: 0}, index=ms_trades_out.index).copy()
    benchtrade_out.values[0, :] = 1000
    benchmark_out = compute_portvals(benchtrade_out)

    ms_portvals_out = ms_portvals_out / ms_portvals_out.iloc[0]
    sl_portvals_out = sl_portvals_out / sl_portvals_out.iloc[0]
    benchmark_out = benchmark_out / benchmark_out.iloc[0]

    plt.figure(figsize=(12, 6))
    plt.plot(ms_portvals_out.index, ms_portvals_out, color='red', label='Manual Strategy')
    plt.plot(sl_portvals_out.index, sl_portvals_out, color='blue', label='Strategy Learner')
    plt.plot(benchmark_out.index, benchmark_out, color='purple', label='Benchmark')
    plt.title('Out-of-sample Performance')
    plt.legend()
    plt.savefig('out_performance.png')
    plt.clf

def author():
    return 'anonymous'

def study_group():
    return 'anonymous'

if __name__ == '__main__':
    experiment_1()