import yfinance as yf
import pandas as pd
import yaml
import os

def load_stock_data(
    ticker: str,
    start_date: str = "2020-01-01",
    end_date: str = "2023-01-01"
) -> pd.DataFrame:
    """
    Download stock data for a single ticker.
    Returns:
        pd.DataFrame
    """

    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False
    )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    df.reset_index(inplace=True)
    df["Ticker"] = ticker

    return df


def load_all_stocks(stock_paths: dict,
                    start_date: str,
                    end_date: str) -> dict:
    """
    Iterates over tickers from YAML.

    Args:
        stock_paths (dict): config["data"]["raw"]["yahoofinance"]

    Returns:
        dict[ticker] = DataFrame
    """

    stock_data = {}

    for ticker in stock_paths.keys():
        df = load_stock_data(
            ticker,
            start_date,
            end_date
        )

        stock_data[ticker] = df

    return stock_data


def save_all_stocks(stock_data: dict,
                    stock_paths: dict) -> None:
    """
    Save using exact YAML paths.
    Args:
        stock_data (dict): dict[ticker] = DataFrame
        stock_paths (dict): config["data"]["raw"]["yahoofinance"]
    Returns:
        None
    """

    for ticker, df in stock_data.items():

        file_path = stock_paths[ticker]
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        df.to_csv(file_path, index=False)

def main():

    with open("../config.yaml", "r") as f:
        config = yaml.safe_load(f)

    stock_paths = config["data"]["raw"]["yahoofinance"]

    start_date = config["dates"]["start"]
    end_date = config["dates"]["end"]

    stock_data = load_all_stocks(
        stock_paths,
        start_date,
        end_date
    )

    save_all_stocks(
        stock_data,
        stock_paths
    )


if __name__ == "__main__":
    main()
