import yaml
import pandas as pd
import os
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb
from functools import reduce


def load_data(path):
    """Load the data from the given path.
    Args:
        path (str): The path to the CSV file.
    Returns:
        pd.DataFrame: The loaded data."""
    
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "ticker"])
    return df

def add_calendar_features(df):
    """Add calendar features to the DataFrame.
    Args:
        df (pd.DataFrame): The input DataFrame with a 'date' column.
    Returns:
        pd.DataFrame: The DataFrame with added calendar features."""
    
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    return df

def time_series_train_test_split(
    df: pd.DataFrame,
    baseline_features: list,
    full_features: list,
    target: str,
    test_size: float = 0.2
):
    """Split the DataFrame into training and testing sets based on time.
    Args:
        df (pd.DataFrame): The input DataFrame with a 'date' column.
        baseline_features (list): List of baseline feature column names.
        full_features (list): List of full feature column names.
        target (str): The target column name.
        test_size (float): The proportion of the dataset to include in the test split.
    Returns:
        dict: A dictionary containing the training and testing sets for features and target.
    """

    df = df.sort_values("date").reset_index(drop=True)

    unique_dates = df["date"].unique()
    split_idx = int(len(unique_dates) * (1 - test_size))

    train_dates = unique_dates[:split_idx]
    test_dates = unique_dates[split_idx:]

    train_df = df[df["date"].isin(train_dates)].copy()
    test_df = df[df["date"].isin(test_dates)].copy()

    X_train_baseline = train_df[baseline_features]
    X_test_baseline = test_df[baseline_features]

    X_train_full = train_df[full_features]
    X_test_full = test_df[full_features]

    y_train = train_df[target]
    y_test = test_df[target]

    return {
        "X_train_baseline": X_train_baseline,
        "X_test_baseline": X_test_baseline,
        "X_train_full": X_train_full,
        "X_test_full": X_test_full,
        "y_train": y_train,
        "y_test": y_test,
        "train_df": train_df,
        "test_df": test_df,
    }

def one_hot_encode_train_test(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    categorical_cols: list
):
    """One-hot encode the categorical columns in the training and testing sets.
    Args:
        X_train (pd.DataFrame): The training feature set.
        X_test (pd.DataFrame): The testing feature set.
        categorical_cols (list): List of categorical column names.
    Returns:
        tuple: A tuple containing the transformed training and testing sets, and the encoder.
    """

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    encoder.fit(X_train[categorical_cols])

    train_encoded = encoder.transform(X_train[categorical_cols])
    test_encoded = encoder.transform(X_test[categorical_cols])
    encoded_cols = encoder.get_feature_names_out(categorical_cols)

    train_encoded_df = pd.DataFrame(
        train_encoded,
        columns=encoded_cols,
        index=X_train.index
    )

    test_encoded_df = pd.DataFrame(
        test_encoded,
        columns=encoded_cols,
        index=X_test.index
    )

    X_train_num = X_train.drop(columns=categorical_cols)
    X_test_num = X_test.drop(columns=categorical_cols)

    X_train_final = pd.concat([X_train_num, train_encoded_df], axis=1)
    X_test_final = pd.concat([X_test_num, test_encoded_df], axis=1)

    return X_train_final, X_test_final



def exclude_all(df):
    """Exclude rows where the subreddit is 'ALL'.
    Args:
        df (pd.DataFrame): The input DataFrame with a 'subreddit' column.
    Returns:
        pd.DataFrame: The DataFrame with rows where 'subreddit' is 'ALL' excluded."""
    
    return df[(df["subreddit"] != "ALL")]


def scale_train_test(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
):
    """Scale the training and testing sets using StandardScaler.
    Args:
        X_train (pd.DataFrame): The training feature set.
        X_test (pd.DataFrame): The testing feature set.
    Returns:
        tuple: A tuple containing the scaled training and testing sets, and the scaler."""
    
    scaler = StandardScaler()
    scaler.fit(X_train)

    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )

    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )

    return X_train_scaled, X_test_scaled

def main():
    with open("../config.yaml", "r") as f:
        config = yaml.safe_load(f)

    PATH_INPUT = config["data"]["processed"]["sentiment"]
    PATH_TEST = config["data"]["final_predictions"]["test"]
    PATH_CV = config["data"]["final_predictions"]["CV"]

    df = load_data(PATH_INPUT)
    df = add_calendar_features(df)
    df = exclude_all(df)
    df = df.dropna()

    meta_features = ["ticker", "subreddit", "day_of_week", "month", "year"]

    market_features = [
        "past_return_7d",
        "past_return_30d",
        "volatility_7d",
        "volatility_30d",
        "Volume"
    ]

    sentiment_features = [
        "sentiment_weighted",
        "sentiment_ema_7d",
        "sentiment_momentum_7d",
        "sentiment_ema_30d",
        "sentiment_weighted_7d",
        "post_count_7d",
        "engagement_momentum_7d",
        "sentiment_std",
        "confidence_mean",
        "post_count",
        "engagement_log",
        "engagement_ema_7d"
    ]
    baseline_features = market_features + meta_features
    full_features = baseline_features + sentiment_features

    raw_targets = ["return_1d", "return_7d", "return_30d"]
    all_test_predictions = []
    for target in raw_targets:
        split = time_series_train_test_split(df, baseline_features, full_features, target)

        X_train_baseline = split["X_train_baseline"]
        X_test_baseline = split["X_test_baseline"]

        X_train_full = split["X_train_full"]
        X_test_full = split["X_test_full"]

        y_train = split["y_train"]
        y_test = split["y_test"]

        train_df = split["train_df"]
        test_df = split["test_df"]

        X_train_baseline = train_df[baseline_features]
        X_test_baseline = test_df[baseline_features]

        X_train_full = train_df[full_features]
        X_test_full = test_df[full_features]

        y_train = train_df[target]
        y_test = test_df[target]

        categorical_cols = ["ticker", "subreddit", "day_of_week", "month", "year"]

        X_train_baseline_enc, X_test_baseline_enc= (
            one_hot_encode_train_test(
                X_train_baseline,
                X_test_baseline,
                categorical_cols
            )
        )

        X_train_full_enc, X_test_full_enc= (
            one_hot_encode_train_test(
                X_train_full,
                X_test_full,
                categorical_cols
            )
        )

        X_train_baseline_scaled, X_test_baseline_scaled = (
            scale_train_test(
                X_train_baseline_enc,
                X_test_baseline_enc
            )
        )

        X_train_full_scaled, X_test_full_scaled = (
            scale_train_test(
                X_train_full_enc,
                X_test_full_enc
            )
        )
    
        tscv = TimeSeriesSplit(n_splits=5)
        unique_dates = train_df["date"].sort_values().unique()

        cv_predictions_storage = []
        for fold, (train_date_idx, val_date_idx) in enumerate(tscv.split(unique_dates)):

            train_dates = unique_dates[train_date_idx]
            val_dates   = unique_dates[val_date_idx]

            fold_train_df = train_df[train_df["date"].isin(train_dates)]
            fold_val_df   = train_df[train_df["date"].isin(val_dates)]

            fold_train_df = fold_train_df.dropna()
            fold_val_df = fold_val_df.dropna()

            X_fold_train_baseline = fold_train_df[baseline_features]
            X_fold_val_baseline   = fold_val_df[baseline_features]

            X_fold_train_full = fold_train_df[full_features]
            X_fold_val_full   = fold_val_df[full_features]

            y_fold_train = fold_train_df[target]
            y_fold_val   = fold_val_df[target]

            X_fold_train_baseline_enc, X_fold_val_baseline_enc = (
                one_hot_encode_train_test(
                    X_fold_train_baseline,
                    X_fold_val_baseline,
                    categorical_cols
                )
            )

            X_fold_train_full_enc, X_fold_val_full_enc = (
                one_hot_encode_train_test(
                    X_fold_train_full,
                    X_fold_val_full,
                    categorical_cols
                )
            )

            X_fold_train_baseline_scaled, X_fold_val_baseline_scaled = (
                scale_train_test(
                    X_fold_train_baseline_enc,
                    X_fold_val_baseline_enc
                )
            )

            X_fold_train_full_scaled, X_fold_val_full_scaled = (
                scale_train_test(
                    X_fold_train_full_enc,
                    X_fold_val_full_enc
                )
            )

            lr_baseline = LinearRegression()
            lr_baseline.fit(
                X_fold_train_baseline_scaled,
                y_fold_train
            )
            y_fold_pred_baseline = lr_baseline.predict(
                X_fold_val_baseline_scaled
            )

            cv_predictions_storage.append(pd.DataFrame({
                "date": fold_val_df["date"].values,
                "ticker": fold_val_df["ticker"].values,
                "subreddit": fold_val_df["subreddit"].values,
                "actual": y_fold_val.values,
                "predicted": y_fold_pred_baseline,
                "model": "Linear",
                "features": "Baseline",
                "fold": fold,
                "target": target

            }))


            lr_full = LinearRegression()
            lr_full.fit(
                X_fold_train_full_scaled,
                y_fold_train
            )
            y_fold_pred_full = lr_full.predict(
                X_fold_val_full_scaled
            )

            cv_predictions_storage.append(pd.DataFrame({
                "date": fold_val_df["date"].values,
                "ticker": fold_val_df["ticker"].values,
                "subreddit": fold_val_df["subreddit"].values,
                "actual": y_fold_val.values,
                "predicted": y_fold_pred_full,
                "model": "Linear",
                "features": "Sentiment",
                "fold": fold,
                "target": target

            }))

        
            lgb_baseline = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            )

            lgb_baseline.fit(
                X_fold_train_baseline_enc,
                y_fold_train
            )

            y_fold_pred_lgb_baseline = lgb_baseline.predict(
                X_fold_val_baseline_enc
            )
            cv_predictions_storage.append(pd.DataFrame({
                "date": fold_val_df["date"].values,
                "ticker": fold_val_df["ticker"].values,
                "subreddit": fold_val_df["subreddit"].values,
                "actual": y_fold_val.values,
                "predicted": y_fold_pred_lgb_baseline,
                "model": "LightGBM",
                "features": "Baseline",
                "fold": fold,
                "target": target
            }))
            
            lgb_full = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            )

            lgb_full.fit(
                X_fold_train_full_enc,
                y_fold_train
            )

            y_fold_pred_lgb_full = lgb_full.predict(
                X_fold_val_full_enc
            )

            cv_predictions_storage.append(pd.DataFrame({
                "date": fold_val_df["date"].values,
                "ticker": fold_val_df["ticker"].values,
                "subreddit": fold_val_df["subreddit"].values,

                "actual": y_fold_val.values,
                "predicted": y_fold_pred_lgb_full,

                "model": "LightGBM",
                "features": "Sentiment",

                "fold": fold,
                "target": target

            }))

        cv_predictions_df = pd.concat(cv_predictions_storage, ignore_index=True)
        os.makedirs(os.path.dirname(PATH_CV[target]), exist_ok=True)
        cv_predictions_df.to_csv(
            PATH_CV[target],
            index=False
        )

        pred_df = test_df[["date", "ticker", "subreddit"]].copy()

        lr_baseline = LinearRegression()
        lr_baseline.fit(X_train_baseline_scaled, y_train)

        pred_df[f"Linear_Baseline_predicted_{target}"] = (
            lr_baseline.predict(X_test_baseline_scaled)
        )

        lr_sentiment = LinearRegression()
        lr_sentiment.fit(X_train_full_scaled, y_train)

        pred_df[f"Linear_Sentiment_predicted_{target}"] = (
            lr_sentiment.predict(X_test_full_scaled)
        )

        lgb_baseline = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            n_jobs=-1,
            verbosity=-1
        )

        lgb_baseline.fit(X_train_baseline_enc, y_train)

        pred_df[f"LGBM_Baseline_predicted_{target}"] = (
            lgb_baseline.predict(X_test_baseline_enc)
        )
        lgb_sentiment = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            n_jobs=-1,
            verbosity=-1
        )

        lgb_sentiment.fit(X_train_full_enc, y_train)

        pred_df[f"LGBM_Sentiment_predicted_{target}"] = (
            lgb_sentiment.predict(X_test_full_enc)
        )

        pred_df[f"actual_{target}"] = y_test.values
        all_test_predictions.append(pred_df)

    final_predictions = reduce(
        lambda left, right: pd.merge(left, right, on=["date", "ticker", "subreddit"]),
        all_test_predictions
    )

    final_predictions = final_predictions.sort_values(["date", "ticker"])

    os.makedirs(os.path.dirname(PATH_TEST), exist_ok=True)
    final_predictions.to_csv(
        PATH_TEST,
        index=False
    )
      

if __name__ == "__main__":
    main()