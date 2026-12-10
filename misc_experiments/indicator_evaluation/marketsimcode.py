import datetime as dt
import os

import numpy as np

import pandas as pd
from util import get_data, plot_data


def compute_portvals(
    orders_df,
    start_val=1000000
):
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


def test_code():
    '''
    Helper function to test code
    '''
    # this is a helper function you can use to test your code
    # note that during autograding his function will not be called.
    # Define input parameters

    of = './orders/orders-02.csv'
    sv = 1000000

    # Process orders
    potvals = compute_portvals(orders_file=of, start_val=sv)
    if isinstance(potvals, pd.DataFrame):
        potvals = potvals[potvals.columns[0]]  # just get the first column
    else:
        'warning, code did not return a DataFrame'

    # Get portfolio stats
    # Here we just fake the data. you should use your code from previous assignments.
    start_date = dt.datetime(2008, 1, 1)
    end_date = dt.datetime(2008, 6, 1)

    cum_ret = (potvals[-1] / potvals[0]) - 1
    avg_daily_ret = potvals.pct_change().dropna().mean()
    std_daily_ret = potvals.pct_change().dropna().std()
    sharpe_ratio = 252**0.5 * avg_daily_ret / std_daily_ret

    spyval = get_data(['SPY'], pd.date_range(start_date, end_date))
    spyval = spyval['SPY']
    cum_ret_SPY = (spyval[-1] / spyval[0]) - 1
    avg_daily_ret_SPY = spyval.pct_change().dropna().mean()
    std_daily_ret_SPY = spyval.pct_change().dropna().std()
    sharpe_ratio_SPY = 252**0.5 * avg_daily_ret / std_daily_ret

    # Compare portfolio against $SPX
    print(f'Date Range: {start_date} to {end_date}')
    print()
    print(f'Sharpe Ratio of Fund: {sharpe_ratio}')
    print(f'Sharpe Ratio of SPY : {sharpe_ratio_SPY}')
    print()
    print(f'Cumulative Return of Fund: {cum_ret}')
    print(f'Cumulative Return of SPY : {cum_ret_SPY}')
    print()
    print(f'Standard Deviation of Fund: {std_daily_ret}')
    print(f'Standard Deviation of SPY : {std_daily_ret_SPY}')
    print()
    print(f'Average Daily Return of Fund: {avg_daily_ret}')
    print(f'Average Daily Return of SPY : {avg_daily_ret_SPY}')
    print()
    print(f'Final Portfolio Value: {potvals[-1]}')

def author():
    return 'anonymous'

def study_group():
    return 'anonymous'

if __name__ == '__main__':
    test_code()
