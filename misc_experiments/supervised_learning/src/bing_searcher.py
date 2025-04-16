#!/usr/bin/python

import json
import os
from pprint import pprint
import re

import requests


class BingSearch:
    """
    Makes a call to the Bing Web Search API with a query and returns relevant web search.
    Documentation: https://docs.microsoft.com/en-us/bing/search-apis/bing-web-search/overview
    """

    def __init__(self, subscription_key: str = None) -> None:
        if subscription_key is None:
            if "AZURE_API_KEY" not in os.environ:
                raise Exception(
                    "AZURE_API_KEY must be declared in the environment. If you do not have one yet, please set up one in the Azure dashboard."
                )
            self.subscription_key = os.environ["AZURE_API_KEY"]
        else:
            self.subscription_key = subscription_key

        self.endpoint = "https://api.bing.microsoft.com/v7.0/search"
        self.mkt = "en-US"

        if not self.is_api_key_valid():
            raise Exception(f"Invalid AZURE_API_KEY {self.subscription_key}")

    # Construct a request
    def search(self, query: str):
        params = {"q": query, "mkt": self.mkt, "max-snippet": 10}
        headers = {"Ocp-Apim-Subscription-Key": self.subscription_key}

        # Call the API
        try:
            response = requests.get(
                self.endpoint, headers=headers, params=params, timeout=10
            )
            response.raise_for_status()

            return response.json()
        except Exception as ex:
            return None

    def is_api_key_valid(self):
        params = {"q": "", "mkt": self.mkt, "max-snippet": 10}
        headers = {"Ocp-Apim-Subscription-Key": self.subscription_key}
        try:
            response = requests.get(
                self.endpoint, headers=headers, params=params, timeout=10
            )
            response.raise_for_status()
        except Exception as ex:
            print(ex)
            return False
        return True


def search_question(question):
    # Step 1: search from web
    # print(f"Step 1: Searching from Web: {question}")
    bing = BingSearch()
    results = bing.search(question)
    if results is None:
        return ""
    pages = results["webPages"]["value"]
    snippet_list = [page["snippet"] for page in pages]

    result = "\n".join(snippet_list)
    return result


def get_buy_sell_sentiment(text):
    patterns = {
        "strong_sell": r"(\d+) strong sell",
        "moderate_sell": r"(\d+) moderate sell",
        "sell": r"(\d+) sell",
        "hold": r"(\d+) hold",
        "buy": r"(\d+) buy",
        "moderate_buy": r"(\d+) moderate buy",
        "strong_buy": r"(\d+) strong buy",
    }

    counts = {
        "strong_sell": 0,
        "moderate_sell": 0,
        "sell": 0,
        "hold": 0,
        "buy": 0,
        "moderate_buy": 0,
        "strong_buy": 0,
    }

    counts["buy"] += max(0, text.lower().count("buy") - 1)
    counts["sell"] += max(0, text.lower().count("sell") - 1)

    for key, pattern in patterns.items():
        match = re.search(pattern, text.lower())
        if match:
            counts[key] = int(match.group(1))

    score = (
        1
        + counts["hold"]
        + 3 * (counts["strong_buy"] + counts["moderate_buy"] + counts["buy"])
    ) / (
        1
        + counts["hold"]
        + 3 * (counts["strong_sell"] + counts["moderate_sell"] + counts["sell"])
    )
    return counts, score


if __name__ == "__main__":
    question = "Average analyst ratings of Erie Indemnity ERIE buy or sell"

    c, s = get_buy_sell_sentiment(search_question(question))
    print(c, s)
