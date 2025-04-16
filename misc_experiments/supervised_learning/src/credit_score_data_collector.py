import os
import sys
import numpy as np
import pandas as pd
import csv_reader
from functools import reduce
import time

# preprocess data from https://www.kaggle.com/datasets/conorsully1/credit-score


def create_label():
    df = csv_reader.read_data("data/credit_score.csv")
    df["CREDIT_RATING"] = np.where(df["CREDIT_SCORE"] > 690, "GOOD", "FAIR")
    df["CREDIT_RATING"] = np.where(
        df["CREDIT_SCORE"] <= 630, "BAD", df["CREDIT_RATING"]
    )

    df.to_csv("data/credit_score_labelled.csv", index=False)
    print(
        np.count_nonzero(df == "BAD"),
        np.count_nonzero(df == "FAIR"),
        np.count_nonzero(df == "GOOD"),
    )


if __name__ == "__main__":
    create_label()
