import os
import sys
import numpy as np
import pandas as pd
import csv_reader
from functools import reduce
from bing_searcher import BingSearch, search_question, get_buy_sell_sentiment
import time

# Preprocess data from https://companiesmarketcap.com/


def collect_data():
    directory = "data/company_data"
    raw_dfs = []
    for filename in os.listdir(directory):
        if filename.endswith(".csv"):
            file_path = os.path.join(directory, filename)
            raw_df = csv_reader.read_data(file_path)
            raw_dfs.append(raw_df)

    raw_df = reduce(
        lambda left, right: pd.merge(
            left, right, on=["Symbol", "country"], how="inner"
        ),
        raw_dfs,
    )

    raw_df = raw_df[
        [
            "Name",
            "Symbol",
            "marketcap",
            "country",
            "price (USD)",
            "earnings_ttm",
            "revenue_ttm",
            "operating_margin_ttm",
            "cash_on_hand",
            "total_assets",
            "total_debt",
            "net_assets",
            "pe_ratio_ttm",
            "pb_ratio",
            "employees_count",
            "dividend_yield_ttm",
            "total_liabilities",
        ]
    ]

    raw_df = csv_reader.filter_dataframe(raw_df, "employees_count", 10, 1000000000)
    names = [n for n in raw_df["Symbol"]]
    print(names[0:2000])
    raw_df.to_csv("data/company_data_clean.csv", index=False)

    raw_df = raw_df[raw_df["country"] == "United States"]
    raw_df = csv_reader.filter_dataframe(
        raw_df, "marketcap", 1000000, 1000000000000000000
    )
    raw_df = csv_reader.filter_dataframe(raw_df, "employees_count", 100, 1000000000)
    raw_df.to_csv("data/us_company_data_clean.csv", index=False)


def enrich_data():
    cache_symbols = set()
    if os.path.exists("data/us_company_analyst_rating.csv"):
        cache = csv_reader.read_data("data/us_company_analyst_rating.csv")
        cache_symbols = set(cache["Symbol"])

    df = csv_reader.read_data("data/us_company_data_clean.csv")
    questions = pd.DataFrame()
    questions["Name"] = df["Name"]
    questions["Symbol"] = df["Symbol"]
    questions["Text"] = df.apply(
        lambda r: f"MarketBeat, Average Analyst Ratings of {r['Name']} {r['Symbol']} Buy or Sell",
        axis=1,
    )

    # select the number of questions
    # questions = questions.iloc[:3]

    columns = [
        "Name",
        "Symbol",
        "strong_sell",
        "moderate_sell",
        "sell",
        "hold",
        "buy",
        "moderate_buy",
        "strong_buy",
        "score",
        "conclusion",
    ]
    answers = pd.DataFrame(columns=columns)

    start = time.time()
    for i in questions.index:
        if questions["Symbol"][i] in cache_symbols:
            continue
        end = time.time()
        print(f"Processing {i} ... time {int(end - start)} seconds")

        q = questions["Text"][i]

        for retry in range(3):
            try:
                print(q)
                c, s = get_buy_sell_sentiment(search_question(q))
                if sum(c.values()) != 0:
                    break
            except Exception as ex:
                print(ex)
                continue

        row_data = {
            "Name": questions["Name"][i],
            "Symbol": questions["Symbol"][i],
            "strong_sell": c["strong_sell"],
            "sell": c["sell"],
            "hold": c["hold"],
            "buy": c["buy"],
            "strong_buy": c["strong_buy"],
            "score": s,
            "conclusion": "BUY" if s > 1 else "SELL",
        }
        row_df = pd.DataFrame([row_data])
        answers = pd.concat([answers, row_df], ignore_index=True)
        answers.to_csv("data/us_company_analyst_rating.csv", index=False)


def combine_data():
    rating_df = csv_reader.read_data("data/us_company_analyst_rating.csv")
    # rating_df["conclusion"] = np.where(rating_df["buy"] > 3, "BUY", "SELL")
    # rating_df["conclusion"] = np.where( ( (rating_df["strong_buy"] > 0) | (rating_df["buy"] > 5) ), "BUY", "SELL")

    # rating_df["conclusion"] = np.where(rating_df["score"] > 3, "BUY", "SELL")

    rating_df["conclusion"] = np.where(rating_df["score"] >= 5, "BUY", "HOLD")
    rating_df["conclusion"] = np.where(
        rating_df["score"] < 1.5, "SELL", rating_df["conclusion"]
    )

    company_df = csv_reader.read_data("data/us_company_data_clean.csv")
    company_df["debt_ratio"] = company_df["total_debt"] / company_df["total_assets"]
    company_df["revenue_ppm"] = (
        company_df["revenue_ttm"] / company_df["employees_count"]
    )
    company_df["earnings_ppm"] = (
        company_df["earnings_ttm"] / company_df["employees_count"]
    )

    # rating_df_selected = rating_df[["Name", "Symbol", "conclusion"]]
    df = pd.merge(company_df, rating_df, on=["Name", "Symbol"], how="inner")
    df.to_csv("data/us_company_data_clean_labelled.csv", index=False)
    print(
        np.count_nonzero(df == "BUY"),
        np.count_nonzero(df == "HOLD"),
        np.count_nonzero(df == "SELL"),
    )


if __name__ == "__main__":
    if not os.path.exists("data/us_company_data_clean.csv"):
        print("Collecting Data...")
        collect_data()
    if not os.path.exists("data/us_company_analyst_rating.csv"):
        print("Enriching Data...")
        enrich_data()
    if not os.path.exists("data/us_company_data_clean_labelled.csv") and os.path.exists(
        "data/us_company_analyst_rating.csv"
    ):
        print("Combining Data...")
        combine_data()
