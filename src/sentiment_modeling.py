import yaml
import pandas as pd
import numpy as np

def load_data(path: str) -> pd.DataFrame:
    """Load a single CSV file.
    Args:
        path (str): The file path to the CSV file.
    Returns:
        pd.DataFrame: The loaded DataFrame.
    """
    return pd.read_csv(path)

def load_yahoo_data(paths_dict: dict) -> pd.DataFrame:
    """Load and combine Yahoo Finance data from multiple CSV files.
    Args:
        paths_dict (dict): A dictionary where keys are ticker symbols and values are file paths to
                            the corresponding CSV files.
    Returns:
        pd.DataFrame: A combined DataFrame containing data from all the specified CSV files.
    """

    dfs = []
    for _, path in paths_dict.items():
        df = pd.read_csv(
            path,
            parse_dates=["Date"]
        )
        df = df.rename(columns={
            "Date": "date",
            "Ticker": "ticker"
        })
        dfs.append(df)
    combined_df = pd.concat(dfs, ignore_index=True)
    return combined_df

def merge_reddit_data(
    df_sentiment: pd.DataFrame,
    df_metadata: pd.DataFrame,
    df_engagement: pd.DataFrame
) -> pd.DataFrame:
    """Merge Reddit sentiment, metadata, and engagement data.
    Args:
        df_sentiment (pd.DataFrame): DataFrame containing sentiment predictions.
        df_metadata (pd.DataFrame): DataFrame containing post metadata.
        df_engagement (pd.DataFrame): DataFrame containing engagement metrics.
    Returns:
        pd.DataFrame: Merged DataFrame with sentiment, metadata, and engagement.
    """
    df_merged = df_sentiment.merge(
        df_metadata,
        on="id",
        how="left",
        suffixes=("", "_meta")
    )
    df_merged = df_merged.merge(
        df_engagement,
        on="id",
        how="left",
        suffixes=("", "_eng")
    )
    
    df_merged.drop(
        columns=["text", "ticker_meta", "subreddit_subscribers", "label"],
        inplace=True,
        errors="ignore"
    )
    return df_merged

def compute_post_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute features for each Reddit post, including sentiment score, engagement weight, and confidence.
    Args:
        df (pd.DataFrame): DataFrame containing merged Reddit data with sentiment, metadata, and
                            engagement.
    Returns:
        pd.DataFrame: DataFrame with computed features for each post.
    """
    df = df.copy()
    df["created_dt"] = pd.to_datetime(df["created_dt"], errors="coerce")
    df = df.dropna(subset=["created_dt"])
    df["date"] = df["created_dt"].dt.floor("D")
    df["sentiment_score"] = (
        df["prob_positive"] - df["prob_negative"]
    )
    df["engagement_weight"] = (
        0.5 * np.log1p(df["score"].clip(lower=0))
        + 0.25 * np.log1p(df["num_comments"].clip(lower=0))
        + 0.1 * np.log1p(df["total_awards_received"].clip(lower=0))
        + 0.1 * np.log1p(df["num_crossposts"].clip(lower=0))
        + 0.05 * df["upvote_ratio"].clip(lower=0, upper=1)
        + 0.01
    )
    df["sentiment_x_weight"] = (
        df["sentiment_score"] * df["engagement_weight"]
    )
    df["confidence"] = df[
        ["prob_positive", "prob_negative", "prob_neutral"]
    ].max(axis=1)
    df = df.sort_values(
        ["ticker", "created_dt"]
    ).reset_index(drop=True)

    return df

def aggregate_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate post-level data to daily level by ticker and subreddit, computing various sentiment and engagement metrics.
    Args:
        df (pd.DataFrame): DataFrame containing post-level features.
    Returns:
        pd.DataFrame: DataFrame aggregated at daily level with computed metrics.
    """

    df = df.copy()
    sub = (
        df.groupby(
            ["ticker", "subreddit", "date"],
            observed=True
        )
        .agg(
            sentiment_mean=("sentiment_score", "mean"),
            sentiment_weighted_sum=("sentiment_x_weight", "sum"),
            engagement_sum=("engagement_weight", "sum"),
            engagement_mean=("engagement_weight", "mean"),
            sentiment_std=("sentiment_score", "std"),
            confidence_mean=("confidence", "mean"),
            post_count=("id", "count")
        )
        .reset_index()
    )
    sub["sentiment_weighted"] = (
        sub["sentiment_weighted_sum"]
        / sub["engagement_sum"].clip(lower=1e-6)
    )
    sub = sub.drop(columns="sentiment_weighted_sum")
    combined = (
        df.groupby(
            ["ticker", "date"],
            observed=True
        )
        .agg(
            sentiment_mean=("sentiment_score", "mean"),
            sentiment_weighted_sum=("sentiment_x_weight", "sum"),
            engagement_sum=("engagement_weight", "sum"),
            engagement_mean=("engagement_weight", "mean"),
            sentiment_std=("sentiment_score", "std"),
            confidence_mean=("confidence", "mean"),
            post_count=("id", "count")
        )
        .reset_index()
    )
    combined["sentiment_weighted"] = (
        combined["sentiment_weighted_sum"]
        / combined["engagement_sum"].clip(lower=1e-6)
    )
    combined["subreddit"] = "ALL"
    combined = combined.drop(columns="sentiment_weighted_sum")
    daily = pd.concat(
        [sub, combined],
        ignore_index=True
    )
    daily["sentiment_std"] = daily["sentiment_std"].fillna(0)
    daily["engagement_log"] = np.log1p(daily["engagement_sum"])
    daily = daily.sort_values(
        ["ticker", "subreddit", "date"]
    ).reset_index(drop=True)

    return daily

def fill_missing_dates(
    df: pd.DataFrame,
    trading_dates: pd.Series
) -> pd.DataFrame:
    """Fill missing dates in the DataFrame for each ticker and subreddit combination.
    Args:
        df (pd.DataFrame): DataFrame containing daily-level features.
        trading_dates (pd.Series): Series of trading dates to ensure all dates are represented.
    Returns:
        pd.DataFrame: DataFrame with missing dates filled and appropriate columns filled with zeros.
    """
    df = df.copy()
    df = df.sort_values(["ticker", "subreddit", "date"])

    all_tickers = df["ticker"].unique()
    all_subreddits = df["subreddit"].unique()

    full_index = pd.MultiIndex.from_product(
        [all_tickers, all_subreddits, trading_dates],
        names=["ticker", "subreddit", "date"]
    )

    df = (
        df.set_index(["ticker", "subreddit", "date"])
        .reindex(full_index)
        .reset_index()
    )

    fill_zero_cols = [
        "post_count",
        "engagement_sum",
        "engagement_log",
        "confidence_mean",
        "sentiment_std",
        "engagement_mean",
    ]

    for col in fill_zero_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    sentiment_cols = [
        "sentiment_weighted",
        "sentiment_mean"
    ]

    for col in sentiment_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    return df

def compute_rolling_signals(
    daily: pd.DataFrame,
    windows=(1, 3, 7, 14, 30),
    min_periods=1
) -> pd.DataFrame:
    """Compute rolling mean and std signals for sentiment and engagement features.
    Args:
        daily (pd.DataFrame): DataFrame containing daily-level features.
        windows (tuple): A tuple of window sizes (in days) for which to compute rolling
                         signals.
        min_periods (int): Minimum number of observations required to compute the rolling
                           statistic. Defaults to 1.
    Returns:
        pd.DataFrame: DataFrame with additional columns for rolling mean and std signals.
    """

    daily = daily.copy()
    daily = daily.sort_values(
        ["ticker", "subreddit", "date"]
    )
    group_cols = ["ticker", "subreddit"]
    for window in windows:
        daily[f"sentiment_weighted_{window}d"] = (
            daily
            .groupby(group_cols)["sentiment_weighted"]
            .transform(
                lambda x: x.shift(1).rolling(
                    window=window,
                    min_periods=min_periods
                ).mean()
            )
        )
        daily[f"sentiment_mean_{window}d"] = (
            daily
            .groupby(group_cols)["sentiment_mean"]
            .transform(
                lambda x: x.shift(1).rolling(
                    window=window,
                    min_periods=min_periods
                ).mean()
            )
        )
        daily[f"sentiment_std_{window}d"] = (
            daily
            .groupby(group_cols)["sentiment_weighted"]
            .transform(
                lambda x: x.shift(1).rolling(
                    window=window,
                    min_periods=min_periods
                ).std()
            )
        )
        daily[f"post_count_{window}d"] = (
            daily
            .groupby(group_cols)["post_count"]
            .transform(
                lambda x: x.shift(1).rolling(
                    window=window,
                    min_periods=min_periods
                ).sum()
            )
        )
        daily[f"engagement_sum_{window}d"] = (
            daily
            .groupby(group_cols)["engagement_sum"]
            .transform(
                lambda x: x.shift(1).rolling(
                    window=window,
                    min_periods=min_periods
                ).sum()
            )
        )
        daily[f"engagement_log_{window}d"] = (
            daily
            .groupby(group_cols)["engagement_log"]
            .transform(
                lambda x: x.shift(1).rolling(
                    window=window,
                    min_periods=min_periods
                ).mean()
            )
        )

    return daily

def compute_decay_signals(
    daily: pd.DataFrame,
    spans=(3, 7, 14, 30)
) -> pd.DataFrame:
    """Compute exponentially weighted moving average (EWMA) signals for sentiment and engagement features.
    Args:
        daily (pd.DataFrame): DataFrame containing daily-level features.
        spans (tuple): A tuple of span values (in days) for which to compute EWMA signals.
    Returns:
        pd.DataFrame: DataFrame with additional columns for EWMA signals.
    """
    daily = daily.copy()
    daily = daily.sort_values(
        ["ticker", "subreddit", "date"]
    )
    group_cols = ["ticker", "subreddit"]
    for span in spans:
        daily[f"sentiment_ema_{span}d"] = (
            daily
            .groupby(group_cols)["sentiment_weighted"]
            .transform(
                lambda x: x.shift(1).ewm(
                    span=span,
                    adjust=False,
                    min_periods=1
                ).mean()
            )
        )
        daily[f"engagement_ema_{span}d"] = (
            daily
            .groupby(group_cols)["engagement_log"]
            .transform(
                lambda x: x.shift(1).ewm(
                    span=span,
                    adjust=False,
                    min_periods=1
                ).mean()
            )
        )
    return daily

def compute_long_memory_decay(
    daily: pd.DataFrame,
    spans=(60, 120, 250)
) -> pd.DataFrame:
    """Compute long-memory decay signals using exponentially weighted moving average (EWMA) for sentiment and engagement features.
    Args:
        daily (pd.DataFrame): DataFrame containing daily-level features.
        spans (tuple): A tuple of span values (in days) for which to compute long-memory decay signals.
    Returns:
        pd.DataFrame: DataFrame with additional columns for long-memory decay signals."""
    daily = daily.copy()
    daily = daily.sort_values(
        ["ticker", "subreddit", "date"]
    )
    group_cols = ["ticker", "subreddit"]
    for span in spans:
        daily[f"sentiment_ema_{span}d"] = (
            daily
            .groupby(group_cols)["sentiment_weighted"]
            .transform(
                lambda x: x.shift(1).ewm(
                    span=span,
                    adjust=False,
                    min_periods=1
                ).mean()
            )
        )
        daily[f"engagement_ema_{span}d"] = (
            daily
            .groupby(group_cols)["engagement_log"]
            .transform(
                lambda x: x.shift(1).ewm(
                    span=span,
                    adjust=False,
                    min_periods=1
                ).mean()
            )
        )
    return daily

def combine_yahoo_data(
    df_sentiment: pd.DataFrame,
    df_yahoo: pd.DataFrame
) -> pd.DataFrame:
    """Combine sentiment data with Yahoo Finance data.
    Args:
        df_sentiment (pd.DataFrame): DataFrame containing sentiment data.
        df_yahoo (pd.DataFrame): DataFrame containing Yahoo Finance data.
    Returns:
        pd.DataFrame: DataFrame with combined sentiment and Yahoo Finance data.
    """
    df_sentiment = df_sentiment.copy()
    df_yahoo = df_yahoo.copy()

    df_sentiment["date"] = pd.to_datetime(df_sentiment["date"])
    df_yahoo["date"] = pd.to_datetime(df_yahoo["date"])

    df_sentiment = df_sentiment.sort_values(["ticker", "date"])
    df_yahoo = df_yahoo.sort_values(["ticker", "date"])

    df = df_sentiment.merge(
        df_yahoo,
        on=["ticker", "date"],
        how="left"
    )

    return df
    
def create_forward_returns(
    df: pd.DataFrame,
    horizons=(1, 3, 7, 14, 30)
) -> pd.DataFrame:
    """Create forward returns for given horizons.
    Args:
        df (pd.DataFrame): DataFrame containing stock price data.
        horizons (tuple): A tuple of horizon values (in days) for which to compute forward returns.
    Returns:
        pd.DataFrame: DataFrame with additional columns for forward returns.
    """
    df = df.copy()
    df = df.sort_values(["ticker", "date"])
    df["Adj Close"] = pd.to_numeric(df["Adj Close"], errors="coerce")
    for h in horizons:
        df[f"return_{h}d"] = (
            df.groupby("ticker")["Adj Close"]
            .transform(lambda x: x.shift(-h) / x - 1)
        )

    return df

def compute_sentiment_momentum(
    df: pd.DataFrame,
    horizons=(1, 3, 7, 14, 30)
) -> pd.DataFrame:
    """Compute sentiment and engagement momentum features for given horizons.
    Args:
        df (pd.DataFrame): DataFrame containing daily-level
                            sentiment and engagement features.
        horizons (tuple): A tuple of horizon values (in days) for which to compute momentum features.
    Returns:
        pd.DataFrame: DataFrame with additional columns for sentiment and engagement momentum features.
    """
    df = df.copy()
    df = df.sort_values(["ticker", "subreddit", "date"])

    for h in horizons:

        df[f"sentiment_momentum_{h}d"] = (
            df["sentiment_weighted"]
            - df[f"sentiment_weighted_{h}d"]
        )

        df[f"engagement_momentum_{h}d"] = (
            df["engagement_log"]
            - df[f"engagement_log_{h}d"]
        )

    return df

def compute_past_returns(
    df: pd.DataFrame,
    horizons=(1, 3, 7, 14, 30)
) -> pd.DataFrame:
    """Compute past returns for given horizons.
    Args:
        df (pd.DataFrame): DataFrame containing stock price data.
        horizons (tuple): A tuple of horizon values (in days) for which to compute past returns.
    Returns:
        pd.DataFrame: DataFrame with additional columns for past returns.
    """

    df = df.copy()
    df = df.sort_values(["ticker", "date"])
    df["Adj Close"] = pd.to_numeric(
        df["Adj Close"],
        errors="coerce"
    )
    for h in horizons:
        df[f"past_return_{h}d"] = (
            df.groupby("ticker")["Adj Close"]
            .transform(lambda x: x / x.shift(h) - 1)
        )

    return df

def compute_volatility(
    df: pd.DataFrame,
    windows=(3, 7, 14, 30)
) -> pd.DataFrame:
    """Compute volatility features using rolling standard deviation of daily returns for given windows.
    Args:
        df (pd.DataFrame): DataFrame containing stock price data.
        windows (tuple): A tuple of window sizes (in days) for which to compute volatility features.
    Returns:
        pd.DataFrame: DataFrame with additional columns for volatility features.
    """

    df = df.copy()
    df = df.sort_values(["ticker", "date"])
    df["Adj Close"] = pd.to_numeric(
        df["Adj Close"],
        errors="coerce"
    )
    df["daily_return"] = (
        df.groupby("ticker")["Adj Close"]
        .transform(lambda x: x.pct_change())
    )
    for w in windows:
        df[f"volatility_{w}d"] = (
            df.groupby("ticker")["daily_return"]
            .transform(
                lambda x: x.shift(1).rolling(
                    window=w,
                    min_periods=1
                ).std()
            )
        )
    df = df.drop(columns="daily_return")
    return df

def select_final_columns(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Select and reorder the final columns for the output DataFrame.
    Args:
        df (pd.DataFrame): DataFrame containing all computed features and target variables.
    Returns:
        pd.DataFrame: DataFrame with selected and reordered columns for final output.
    """

    df = df.copy()
    cols_to_keep = [
        # identifiers
        "ticker",
        "date",
        "subreddit",
        # core sentiment
        "sentiment_weighted",
        "sentiment_weighted_7d",
        "sentiment_ema_7d",
        "sentiment_ema_30d",
        "sentiment_momentum_7d",
        "sentiment_std",
        "confidence_mean",
        # attention
        "post_count",
        "post_count_7d",
        "engagement_log",
        "engagement_ema_7d",
        "engagement_momentum_7d",
        # market features
        "past_return_7d",
        "past_return_30d",
        "volatility_7d",
        "volatility_30d",
        "Volume",

        # targets
        "return_1d",
        "return_7d",
        "return_30d",
    ]
    df = df[cols_to_keep]

    return df

def main()->None:
    with open("../config.yaml", "r") as f:
        config = yaml.safe_load(f)

    PATH_SENTIMENT = config["data"]["processed"]["reddit"]["posts"]["FT_sentiment_predicted"]
    PATH_METADATA = config["data"]["processed"]["reddit"]["posts"]["metadata"]
    PATH_ENGAGEMENT = config["data"]["processed"]["reddit"]["posts"]["engagement"]
    PATH_YAHOO = config["data"]["raw"]["yahoofinance"]
    PATH_SENTIMENT = config["data"]["processed"]["sentiment"]

    df_sentiment = load_data(PATH_SENTIMENT)
    df_metadata = load_data(PATH_METADATA)
    df_engagement = load_data(PATH_ENGAGEMENT)
    df_yahoo = load_yahoo_data(PATH_YAHOO)
    df_merged = merge_reddit_data(df_sentiment, df_metadata, df_engagement)
    df_features = compute_post_features(df_merged)
    df_daily = aggregate_daily(df_features)
    trading_dates = pd.to_datetime(df_yahoo["date"]).sort_values().unique()
    df_daily = fill_missing_dates(df_daily, trading_dates)
    df_rolling = compute_rolling_signals(df_daily)
    df_decay = compute_decay_signals(df_rolling)
    df_decay_long = compute_long_memory_decay(df_decay)
    df_momentum = compute_sentiment_momentum(df_decay_long)
    df_yahoo = create_forward_returns(df_yahoo)
    

    df_yahoo = compute_past_returns(df_yahoo)
    df_yahoo = compute_volatility(df_yahoo)
    df_final = combine_yahoo_data(df_momentum, df_yahoo)
    df_final = select_final_columns(df_final)
    df_final.to_csv(
        "../data/processed/sentiment_features_v1.csv",
        index=False,
        date_format="%Y-%m-%d"
    )
    
    return None

if __name__ == "__main__":
    main()