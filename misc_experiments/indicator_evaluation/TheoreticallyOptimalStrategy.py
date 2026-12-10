import numpy as np
import pandas as pd
import datetime as dt
import matplotlib.pyplot as plt
from util import get_data, get_orders_data_file

def testPolicy(symbol='AAPL', sd=dt.datetime(2010, 1, 1), ed=dt.datetime(2011,12,31), sv = 100000):
    dates = pd.date_range(sd, ed)
    prices = get_data([symbol], dates)

    trades = pd.DataFrame(index=prices.index, columns=[symbol])
    trades[symbol] = 0
    position = 0

    for i in range(len(prices) - 1):
        if prices[symbol].iloc[i] < prices[symbol].iloc[i + 1]:
            # if price is going up tomorrow, buy to have long position of 1000
            if position <= 0:
                trades[symbol].iloc[i] = 1000 - position
                position = 1000
        elif prices[symbol].iloc[i] > prices[symbol].iloc[i + 1]:
            # if price is going down tomorrow, sell have short position 0f 1000
            if position >= 0:
                trades[symbol].iloc[i] = -1000 - position
                position = -1000

    # close out the position to 0
    trades[symbol].iloc[-1] = -position
    position = 0

    #trades.to_csv("trades.csv")
    return trades


def author():
    return 'anonymous'

def study_group():
    return 'anonymous'
