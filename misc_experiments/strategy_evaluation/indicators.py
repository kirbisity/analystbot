import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime as dt

def bollinger_bands(prices, window=20, image=False):
    sma = prices.rolling(window=window).mean()
    std = prices.rolling(window=window).std()
    upper_band = sma + (std * 2)
    lower_band = sma - (std * 2)
    bb_value = (prices - sma) / (2 * std)

    if(image):
        plt.figure(figsize=(10, 6))
        plt.plot(prices, label='Price', color='blue')
        plt.plot(sma, label='SMA', color='orange')
        plt.plot(upper_band, label='Upper Band', color='green')
        plt.plot(lower_band, label='Lower Band', color='red')
        plt.fill_between(prices.index, lower_band, upper_band, color='gray', alpha=0.2)
        plt.title('Bollinger Bands')
        plt.legend(loc='best')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.grid(True)
        plt.savefig(f'bollinger_bands.png')
        plt.clf

    return bb_value.fillna(0)


def rsi(prices, window=14, image=False):
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))

    if(image):
        plt.figure(figsize=(10, 6))
        plt.plot(rsi, label='RSI', color='blue')
        plt.axhline(70, color='red', linestyle='--')
        plt.axhline(30, color='green', linestyle='--')
        plt.title('Relative Strength Index (RSI)')
        plt.legend(loc='best')
        plt.xlabel('Date')
        plt.ylabel('RSI')
        plt.grid(True)
        plt.savefig(f'rsi.png')
        plt.clf

    return rsi.fillna(0)


def roc(prices, window=10, image=False):
    roc = ((prices - prices.shift(window)) / prices.shift(window)) * 100

    if(image):
        plt.figure(figsize=(10, 6))
        plt.plot(roc, label='ROC', color='blue')
        plt.title('Rate of Change (ROC)')
        plt.legend(loc='best')
        plt.xlabel('Date')
        plt.ylabel('ROC')
        plt.grid(True)
        plt.savefig(f'roc.png')
        plt.clf

    return roc.fillna(0)


def stochastic(prices, window=14, image=False):
    low = prices.rolling(window=window).min()
    high = prices.rolling(window=window).max()
    k_percent = (prices - low) / (high - low) * 100
    d_percent = k_percent.rolling(window=3).mean()

    si_overbought = pd.Series(80, index=prices.index)
    si_oversold = pd.Series(20, index=prices.index)

    if(image):
        plt.figure(figsize=(10, 6))
        plt.plot(k_percent, label='%K', color='blue')
        plt.plot(d_percent, label='%D', color='orange')
        plt.plot(si_overbought, label='overbought', color='red', linestyle='--')
        plt.plot(si_oversold, label='oversold', color='green', linestyle='--')
        plt.title('Stochastic Indicator')
        plt.legend(loc='best')
        plt.xlabel('Date')
        plt.ylabel('Value')
        plt.grid(True)
        plt.savefig(f'stochastic.png')
        plt.clf

    return k_percent.fillna(0)


def percentage_price_oscillator(prices, short_window=12, long_window=26, image=False):
    short_ema = prices.ewm(span=short_window, adjust=False).mean()
    long_ema = prices.ewm(span=long_window, adjust=False).mean()
    ppo = (short_ema - long_ema) / long_ema * 100

    if(image):
        plt.figure(figsize=(10, 6))
        plt.plot(ppo, label='PPO', color='blue')
        plt.title('Percentage Price Oscillator (PPO)')
        plt.legend(loc='best')
        plt.xlabel('Date')
        plt.ylabel('PPO')
        plt.grid(True)
        plt.savefig(f'ppo.png')
        plt.clf

    return ppo.fillna(0)


def author():
    return 'anonymous'

def study_group():
    return 'anonymous'