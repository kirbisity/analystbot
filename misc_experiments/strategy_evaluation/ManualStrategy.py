import datetime as dt
import random
import numpy as np
import pandas as pd
import util as ut

from indicators import bollinger_bands, rsi, roc, stochastic, percentage_price_oscillator

class ManualStrategy(object):

    def __init__(self, verbose=False, impact=0.0, commission=0.0):
        self.verbose = verbose
        self.impact = impact
        self.commission = commission

    def add_evidence(
        self,
        symbol="IBM",
        sd=dt.datetime(2008, 1, 1),
        ed=dt.datetime(2009, 1, 1),
        sv=10000,
    ):
        pass

    def testPolicy(
        self,
        symbol,
        sd,
        ed,
        sv=10000,
    ):
        dates = pd.date_range(sd, ed)
        prices_all = ut.get_data([symbol], dates)
        prices = prices_all[symbol]
        trades = prices_all[[symbol,]].copy()  # only portfolio symbols
        trades.values[:, :] = 0  # set them all to nothing

        # Calculate indicators
        bb_values = bollinger_bands(prices, image=False)
        rsi_values = rsi(prices, image=False)
        roc_values = roc(prices, image=False)

        holding = 0
        for i in range(1, len(prices)):
            signal = 0
            if (bb_values[i] < -1 or rsi_values[i] < 30 or roc_values[i] < -5):
                signal = 1  # Long
            elif (bb_values[i] > 1 or rsi_values[i] > 70 or roc_values[i] > 5):
                signal = -1  # Short
            else:
                signal = 0

            # Determine the trade based on the signal and current holding
            if signal == 1:
                trades.iloc[i] = 1000 - holding
                holding = 1000
            elif signal == -1:
                trades.iloc[i] = -1000 - holding
                holding = -1000
            else:
                trades.iloc[i] = 0

        #trades.to_csv("df_trades0.csv")
        return trades

    def author(self):
        return "anonymous"

    def study_group(self):
        return "anonymous"

if __name__ == "__main__":
    sl = ManualStrategy()
    #df_trades = sl.testPolicy(symbol = "AAPL", sd=dt.datetime(2010, 1, 1), ed=dt.datetime(2011,12,31), sv = 100000)
    #df_trades.to_csv("df_trades.csv")
    #print(df_trades)