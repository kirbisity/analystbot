""""""
"""
Template for implementing StrategyLearner  (c) 2016 Tucker Balch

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
GT User ID: tb34 (replace with your User ID)
GT ID: 900897987 (replace with your GT ID)
"""

import datetime as dt
import random
import numpy as np
import pandas as pd
import util as ut

from indicators import bollinger_bands, rsi, roc, stochastic, percentage_price_oscillator
from QLearner import QLearner
from RTLearner import RTLearner

class StrategyLearner(object):
    """
    A strategy learner that can learn a trading policy using the same indicators used in ManualStrategy.

    :param verbose: If “verbose” is True, your code can print out information for debugging.
        If verbose = False your code should not generate ANY output.
    :type verbose: bool
    :param impact: The market impact of each transaction, defaults to 0.0
    :type impact: float
    :param commission: The commission amount charged, defaults to 0.0
    :type commission: float
    """
    # constructor
    def __init__(self, verbose=False, impact=0.0, commission=0.0):
        """
        Constructor method
        """
        self.mode = "RT" # Q, RT
        self.verbose = verbose
        self.impact = impact
        self.commission = commission
        self.RT_learner = RTLearner(leaf_size=5, verbose=verbose)
        self.Q_learner = QLearner(num_states=1000, num_actions=3, alpha=0.2, gamma=0.9, rar=0.5, radr=0.99, dyna=0, verbose=verbose)

    # this method should create a QLearner, and train it for trading
    def add_evidence(
        self,
        symbol="IBM",
        sd=dt.datetime(2008, 1, 1),
        ed=dt.datetime(2009, 1, 1),
        sv=10000,
    ):
        """
        Trains your strategy learner over a given time frame.

        :param symbol: The stock symbol to train on
        :type symbol: str
        :param sd: A datetime object that represents the start date, defaults to 1/1/2008
        :type sd: datetime
        :param ed: A datetime object that represents the end date, defaults to 1/1/2009
        :type ed: datetime
        :param sv: The starting value of the portfolio
        :type sv: int
        """

        dates = pd.date_range(sd, ed)
        prices_all = ut.get_data([symbol], dates)
        prices = prices_all[symbol]

        # Calculate indicators
        bb_values = bollinger_bands(prices, image=False)
        rsi_values = rsi(prices, image=False)
        roc_values = roc(prices, image=False)

        # Normalize
        bb_values = (bb_values - bb_values.mean()) / bb_values.std()
        rsi_values = (rsi_values - rsi_values.mean()) / rsi_values.std()
        roc_values = (roc_values - roc_values.mean()) / roc_values.std()

        roc_values.fillna(0)

        # Create feature matrix and labels
        X = np.column_stack((bb_values, rsi_values, roc_values))
        Y = prices.shift(-1) - prices
        
        # Remove last row since Y will have one less element due to shift
        X = X[:-1]
        Y = Y[:-1]
    
        # Train the RTLearner
        if self.mode == "RT":
            Xnp = np.array(X)
            Ynp = np.array(Y)
            self.RT_learner.add_evidence(Xnp, Ynp)


        # Q learner
        if self.mode == "Q":
            states = self.compute_states(bb_values, rsi_values, roc_values)
            rewards = self.compute_rewards(prices, self.impact, self.commission)

            for t in range(len(states) - 1):
                s = states[t]
                s_prime = states[t + 1]
                r = rewards[t]
                self.Q_learner.query(s_prime, r)

    # this method should use the existing policy and test it against new data
    def testPolicy(
        self,
        symbol="IBM",
        sd=dt.datetime(2009, 1, 1),
        ed=dt.datetime(2010, 1, 1),
        sv=10000,
    ):
        """
        Tests your learner using data outside of the training data

        :param symbol: The stock symbol that you trained on on
        :type symbol: str
        :param sd: A datetime object that represents the start date, defaults to 1/1/2008
        :type sd: datetime
        :param ed: A datetime object that represents the end date, defaults to 1/1/2009
        :type ed: datetime
        :param sv: The starting value of the portfolio
        :type sv: int
        :return: A DataFrame with values representing trades for each day. Legal values are +1000.0 indicating
            a BUY of 1000 shares, -1000.0 indicating a SELL of 1000 shares, and 0.0 indicating NOTHING.
            Values of +2000 and -2000 for trades are also legal when switching from long to short or short to
            long so long as net holdings are constrained to -1000, 0, and 1000.
        :rtype: pandas.DataFrame
        """
        dates = pd.date_range(sd, ed)
        prices_all = ut.get_data([symbol], dates)
        prices = prices_all[symbol]
        
        # Calculate indicators
        bb_values = bollinger_bands(prices, image=False)
        rsi_values = rsi(prices, image=False)
        roc_values = roc(prices, image=False)

        # Normalize
        bb_values = (bb_values - bb_values.mean()) / bb_values.std()
        rsi_values = (rsi_values - rsi_values.mean()) / rsi_values.std()
        roc_values = (roc_values - roc_values.mean()) / roc_values.std()

        # Create feature matrix
        X = np.column_stack((bb_values, rsi_values, roc_values))

        # Generate trades based on predicted changes
        trades = prices_all[[symbol,]].copy()  # only portfolio symbols
        trades.values[:, :] = 0  # set them all to nothing

        holding = 0

        if self.mode == "Q":
            states = self.compute_states(bb_values, rsi_values, roc_values)
            for t in range(len(states)):
                s = states[t]
                action = self.Q_learner.querysetstate(s)
                if action == 2:  # Hold
                    trades.iloc[t] = 0
                elif action == 1:  # Long
                    trades.iloc[t] = 1000 - holding
                    holding = 1000
                elif action == 0:  # Short
                    trades.iloc[t] = -1000 - holding
                    holding = -1000

        elif self.mode == "RT":
            predicted_changes = self.RT_learner.query(X)

            for t in range(len(predicted_changes)):
                #print(predicted_changes[t])
                if predicted_changes[t] > 0:  # Predicting price will go up
                    trades.iloc[t] = 1000 - holding
                    holding = 1000
                elif predicted_changes[t] < 0:  # Predicting price will go down
                    trades.iloc[t] = -1000 - holding
                    holding = -1000
                else:
                    trades.iloc[t] = 0

        return trades

    def compute_states(self, bb_values, rsi_values, roc_values):
        bb_bins = pd.qcut(bb_values, 10, labels=False, duplicates='drop')
        rsi_bins = pd.qcut(rsi_values, 10, labels=False, duplicates='drop')
        roc_bins = pd.qcut(roc_values, 10, labels=False, duplicates='drop')
        states = bb_bins * 100 + rsi_bins * 10 + roc_bins
        return states

    def compute_rewards(self, prices, impact, commission):
        rewards = prices.diff().shift(-1) - commission - impact * prices.diff().shift(-1).abs()
        return rewards.fillna(0)

    def author(self):
        return "anonymous"

    def study_group(self):
        return "anonymous"


if __name__ == "__main__":
    sl = StrategyLearner()
    symbol='AAPL'
    in_sd = dt.datetime(2008, 1, 1)
    in_ed = dt.datetime(2009, 12, 31)
    out_sd = dt.datetime(2010, 1, 1)
    out_ed = dt.datetime(2011, 12, 31)
    sl.add_evidence(symbol=symbol, sd=in_sd, ed=in_ed)
    df_trades = sl.testPolicy(symbol=symbol, sd=out_sd, ed=out_ed, sv = 100000)
    df_trades.to_csv("df_trades.csv")
    #print(df_trades)