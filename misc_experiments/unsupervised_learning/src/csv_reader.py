import numpy as np
import pandas as pd


def read_data(filename):
    if filename.endswith(".csv"):
        df = pd.read_csv(filename)
    return df


def filter_dataframe(df, column, lower_bound, upper_bound):
    df = df[df[column] <= upper_bound]
    df = df[df[column] >= lower_bound]
    return df
