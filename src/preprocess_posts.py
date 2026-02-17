import pandas as pd
import yaml
import re
import pandas as pd


def load_jsonl(path, chunksize=25_000):
    """Load a JSONL file in chunks and concatenate them into a single DataFrame.
    Args:
        path (str): Path to the JSONL file.
        chunksize (int): Number of lines to read at a time.
    Returns:
        pd.DataFrame: The concatenated DataFrame containing all the data from the JSONL file.
    """
    chunks = []
    for chunk in pd.read_json(path, lines=True, chunksize=chunksize):
        chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)

def filter_single_stock_posts(df: pd.DataFrame, stock_selection: dict) -> pd.DataFrame:
    """
    Keep only posts that mention exactly ONE stock from stock_selection.
    Args:
    - df: DataFrame with 'title' and 'selftext' columns.
    - stock_selection: dict of {ticker: {"name": str, "aliases": [str]}}
    Returns:
    - Filtered DataFrame with only posts mentioning exactly one stock.
    """
    stock_patterns = {}
    for ticker, info in stock_selection.items():
        aliases = info["aliases"]

        alias_patterns = []
        for alias in aliases:
            escaped = re.escape(alias)
            pattern = rf"\b\$?{escaped}\b"
            alias_patterns.append(pattern)

        combined = "|".join(alias_patterns)
        stock_patterns[ticker] = re.compile(combined, re.IGNORECASE)

    def find_stock_mentions(text):
        if pd.isna(text):
            return set()

        mentioned = set()

        for ticker, pattern in stock_patterns.items():
            if pattern.search(text):
                mentioned.add(ticker)

        return mentioned

    combined_text = df["title"].fillna("") + " " + df["selftext"].fillna("")
    stock_mentions = combined_text.apply(find_stock_mentions)
    mask = stock_mentions.apply(lambda x: len(x) == 1)
    filtered_df = df[mask].copy()
    filtered_df["ticker"] = stock_mentions[mask].apply(lambda x: next(iter(x)))

    return filtered_df


def concat_dfs(df_investing: pd.DataFrame, df_stocks: pd.DataFrame, df_wsb: pd.DataFrame) -> pd.DataFrame:
    """
    Concatenate individual stock DataFrames into a single DataFrame.
    Args:
    - df_investing (pd.DataFrame): DataFrame containing investing posts.
    - df_stocks (pd.DataFrame): DataFrame containing stocks posts.
    - df_wsb (pd.DataFrame): DataFrame containing wallstreetbets posts.
    Returns:
    - pd.DataFrame: A single concatenated DataFrame.
    """
    df_investing["subreddit"] = "investing"
    df_stocks["subreddit"] = "stocks"
    df_wsb["subreddit"] = "wallstreetbets"

    df_all = pd.concat(
        [
            df_investing,
            df_stocks,
            df_wsb
        ],
        ignore_index=True,
        sort=False
    )

    return df_all


KEEP_FLAIRS = {
    "question","yolo","news","profit","dd","loss","chart",
    "options","advicerequest","discussion","stocks",
    "tickerdiscussion","advice","",
    None,
    "technicals","tickernews","fundamentals","storytime",
    "trades","tickerquestion","etfs","futures","correction",
    "earnings","forex"
}

REMOVE_FLAIRS = {
    "meme","shitpost","satire","donation","resources",
    "suggestion","offtopic","mods","conspiracy","daily",
    "ama","books","weekend","Announcements ",
    "f2efc60a-8393-11e8-9a9b-0ea32396a91e"
}

DROP_COLS = [
    "awarders","archived","author_flair_background_color",
    "author_flair_css_class","author_flair_template_id",
    "author_flair_text","author_flair_text_color",
    "author_flair_richtext","author_created_utc",
    "author_fullname","author_patreon_flair",
    "author_premium","author_cakeday","can_gild",
    "can_mod_post","category","content_categories",
    "contest_mode","discussion_type","is_crosspostable",
    "is_meta","is_original_content","is_robot_indexable",
    "link_flair_background_color","link_flair_richtext",
    "link_flair_text","link_flair_text_color",
    "link_flair_type","link_flair_template_id",
    "locked","media","media_embed","media_only",
    "no_follow","parent_whitelist_status","pinned",
    "pwls","quarantine","removal_reason","removed_by",
    "retrieved on","secure_media","secure_media_embed",
    "send_replies","spoiler","stickied","subreddit_id",
    "subreddit_name_prefixed","subreddit_type",
    "suggested_sort","thumbnail","thumbnail_height",
    "thumbnail_width","treatment_tags","wls","name",
    "preview","hide_score","is_created_from_ads_ui",
    "retrieved_utc","media_metadata","banned_by",
    "view_count","event_end","event_is_live",
    "event_start","url_overridden_by_dest",
    "call_to_action","crosspost_parent_list",
    "poll_data","gallery_data","collections",
    "live_audio","tournament_data", "domain",
    "hidden", "is_self", "removed_by_category", 
    "author_flair_type", "permalink", "url", "retrieved_on",
    "selftext", "title", "crosspost_parent", "edited", "ups",
    "gilded", "gildings", "top_awarded_type", "all_awardings",
    "is_edited", "subreddit_subscribers"
]

FILTER_DROP_COLS = [
    "allow_live_comments",
    "author",
    "distinguished",
    "is_reddit_media_domain",
    "is_video",
    "over_18",
    "whitelist_status",
    "post_hint",
    "is_gallery",
    "created_utc",
    "link_flair_css_class"
]

def convert_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert 'created_utc' from UNIX timestamp to datetime and store in 'created_dt'.
    Args:
        df (pd.DataFrame): Input DataFrame with 'created_utc' column.
    Returns:
        pd.DataFrame: DataFrame with new 'created_dt' column.
        """
    df["created_dt"] = pd.to_datetime(df["created_utc"], unit="s", errors="coerce")
    return df

def convert_edited(df: pd.DataFrame) -> pd.DataFrame:
    """Convert 'edited' column to binary 'is_edited' column.
    Args:
        df (pd.DataFrame): Input DataFrame with 'edited' column.
    Returns:
        pd.DataFrame: DataFrame with new boolean 'is_edited' column.
    """
    df["is_edited"] = df["edited"].apply(
        lambda x: 0 if (pd.isna(x) or x == 0 or x is False) else 1
    )
    return df

def combine_title_selftext(df: pd.DataFrame) -> pd.DataFrame:
    """Combine 'title' and 'selftext' columns into a single 'text' column.
    Args:
        df (pd.DataFrame): Input DataFrame with 'title' and 'selftext' columns.
    Returns:
        pd.DataFrame: DataFrame with new 'text' column.
    """
    df["text"] = df["title"].fillna("") + " " + df["selftext"].fillna("")
    return df

def filter_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Apply various filters to remove unwanted posts based on specific criteria.
    Args:
        df (pd.DataFrame): Input DataFrame to be filtered.
    Returns:
        pd.DataFrame: Filtered DataFrame with unwanted posts removed.
    """
    df = df[df["allow_live_comments"] != True]
    df = df[df["author"] != "AutoModerator"]
    df = df[df["distinguished"] != "moderator"]
    df = df[df["is_reddit_media_domain"] != True]
    df = df[df["is_video"] != True]
    df = df[df["over_18"] != True]
    df = df[df["is_gallery"] != 1.0]
    df = df[df["whitelist_status"] != "promo_adult_nsfw"]
    df = df[
        df["selftext"].notna() &
        (~df["selftext"].str.strip().isin(["", "[deleted]", "[removed]"]))
    ]
    df = df[
        df["post_hint"].isna() |
        (df["post_hint"] == "self")
    ]
    df = df[
        df["domain"].notna() &
        (df["domain"].str.startswith("self."))
    ]
    df = df[df["is_self"] == True]
    df = df[df["removed_by_category"].isna()]

    return df

def filter_flairs(df: pd.DataFrame) -> pd.DataFrame:
    """Filter posts based on their flair.
    Args:
        df (pd.DataFrame): Input DataFrame with 'link_flair_css_class' column.
    Returns:
        pd.DataFrame: DataFrame with only posts having desired flairs.
    """
    flair = df["link_flair_css_class"]
    keep_mask = flair.isna() | flair.isin(KEEP_FLAIRS)
    remove_mask = flair.isin(REMOVE_FLAIRS)
    df = df[keep_mask & ~remove_mask]

    return df

def drop_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop unnecessary columns from the DataFrame.
    Args:
        df (pd.DataFrame): Input DataFrame with many columns.
    Returns:
        pd.DataFrame: DataFrame with unnecessary columns dropped.
    """
    df = df.drop(columns=DROP_COLS + FILTER_DROP_COLS, errors="ignore")
    
    return df

def wrangle(df: pd.DataFrame) -> pd.DataFrame:
    """Apply a series of preprocessing steps to the DataFrame.
    Args:
        df (pd.DataFrame): Input DataFrame to be wrangled.
    Returns:
        pd.DataFrame: Cleaned DataFrame.
    """
    df = df.copy()
    df = convert_dates(df)
    df = convert_edited(df)
    df = filter_rows(df)
    df = filter_flairs(df)
    df = combine_title_selftext(df)
    df = drop_columns(df)

    return df






def split_dataframes(df: pd.DataFrame)-> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the cleaned DataFrame into three separate DataFrames for engagement, metadata, and sentiment
    Args:
        df (pd.DataFrame): Cleaned DataFrame containing all relevant columns.
    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: A tuple containing the engagement, metadata, and sentiment DataFrames.
    """
    
    engagement = df[
        [
            "id",
            "score",
            "upvote_ratio",
            "total_awards_received",
            "num_comments",
            "num_crossposts",
        ]
    ].copy()

    metadata = df[
        [
            "id",
            "created_dt",
            "ticker",
            "subreddit"
        ]
    ].copy()

    sentiment = df[
        [
            "id",
            "text",
        ]
    ].copy()

    return engagement, metadata, sentiment



def main() -> None:

    # Load configuration
    with open("../config.yaml", "r") as f:
        config = yaml.safe_load(f)

    PATHS_RAW = config["data"]["raw"]["reddit"]["posts"]
    PATHS_PROCESSED = config["data"]["processed"]["reddit"]["posts"]
    INVESTING_PATH_RAW = PATHS_RAW["investing"]
    STOCKS_PATH_RAW = PATHS_RAW["stocks"]
    WSB_PATH_RAW = PATHS_RAW["wallstreetbets"]
    STOCK_SELECT = config["stock_selection"]

    # Load datasets
    df_investing = load_jsonl(INVESTING_PATH_RAW)
    df_stocks = load_jsonl(STOCKS_PATH_RAW)
    df_wsb = load_jsonl(WSB_PATH_RAW)

    # Filter datasets to only include posts mentioning exactly one stock from stock_selection
    df_investing_filtered_stocks = filter_single_stock_posts(df_investing, STOCK_SELECT)
    df_stocks_filtered_stocks = filter_single_stock_posts(df_stocks, STOCK_SELECT)
    df_wsb_filtered_stocks = filter_single_stock_posts(df_wsb, STOCK_SELECT)

    # Concatenate all filtered datasets
    df_all = concat_dfs(df_investing_filtered_stocks, df_stocks_filtered_stocks, df_wsb_filtered_stocks)

    # Apply preprocessing steps to create cleaned DataFrame
    df_clean = wrangle(df_all)

    # Separate cleaned DataFrame into engagement, metadata and sentiment
    engagement, metadata, sentiment = split_dataframes(df_clean)

    # Save the three DataFrames to CSV files
    engagement.to_csv(PATHS_PROCESSED["engagement"], index=False)
    metadata.to_csv(PATHS_PROCESSED["metadata"], index=False)
    sentiment.to_csv(PATHS_PROCESSED["sentiment"], index=False)

    return None


if __name__ == "__main__":
    main()