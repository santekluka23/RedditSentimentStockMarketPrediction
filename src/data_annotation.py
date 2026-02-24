import yaml
import pandas as pd
import json
from openai import OpenAI, api_key
import pandas as pd
import json
from openai import OpenAI
import pandas as pd
import json
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

def label_training_data(df: pd.DataFrame) -> pd.DataFrame:
    """Label financial sentiment using GPT-4.1-mini with regards to the ticker column.
    Args:
        df (pd.DataFrame): DataFrame containing 'ticker' and 'text' columns to
        be labeled for sentiment.
        api_key (str): OpenAI API key for authentication.
    Returns:
        pd.DataFrame: The input DataFrame with an additional 'label' column containing
        the sentiment labels ('positive', 'negative', 'neutral') assigned by GPT-4.1-mini.
    """
    # provide correct API key as an argument
    client = OpenAI(api_key=OPENAI_API_KEY)
    batch_size = 50
    labels = {}

    for start in range(0, len(df), batch_size):

        batch = df.iloc[start:start + batch_size]

        prompt = (
            "Label sentiment of each TEXT with respect to its TICKER.\n"
            "Allowed labels: positive, negative, neutral.\n"
            "Return ONLY valid JSON list like:\n"
            '[{"index": 0, "label": "positive"}]\n\n'
            f"Data:\n{batch[['ticker', 'text']].reset_index().to_json(orient='records')}"
        )

        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            temperature=0,
            messages=[{"role": "user", "content": prompt}]
        )

        result = json.loads(response.choices[0].message.content)

        for item in result:
            labels[item["index"]] = item["label"]

    df["label"] = df.index.map(labels)

    return df




def create_train_set(path_train:str, path_test:str, path_sentiment:str, path_metadata:str)->None:
    """Creates the training set for FinBERT fine-tuning by excluding test set entries from the sentiment dataset.
    Args:
        path_train (str): Path to save the resulting training set CSV.
        path_test (str): Path to the test set CSV, used to identify entries to exclude
        path_sentiment (str): Path to the full sentiment dataset CSV.
        path_metadata (str): Path to the metadata CSV.
    Returns:
        None: The function saves the resulting training set to the specified path and does not return any value.
    """
    df_sentiment = pd.read_csv(path_sentiment)
    df_test = pd.read_csv(path_test)
    df_metadata = pd.read_csv(path_metadata)

    df_train = df_sentiment[~df_sentiment['id'].isin(df_test['id'])]
    df_train = pd.merge(df_train, df_metadata, on='id', how='left')
    df_train.drop(columns=['subreddit', 'created_dt', 'subreddit_subscribers'], inplace=True)
    df_train = label_training_data(df_train)

    df_train.to_csv(path_train, index=False)

    return None


def main()->None:
    with open("../config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # PATHS
    PATH_TRAIN = config["data"]["processed"]["reddit"]["posts"]["train"]
    PATH_TEST = config["data"]["processed"]["reddit"]["posts"]["test"]
    PATH_METADATA = config["data"]["processed"]["reddit"]["posts"]["metadata"]
    PATH_SENTIMENT = config["data"]["processed"]["reddit"]["posts"]["sentiment"]
    API_KEY = config["openai_api_key"]

    create_train_set(PATH_TRAIN, PATH_TEST, PATH_SENTIMENT, PATH_METADATA)

    return None

if __name__ == "__main__":
    main()
      
