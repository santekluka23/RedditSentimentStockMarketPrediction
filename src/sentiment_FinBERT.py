"""This script is designed to read processed post data from CSV file, and based on post title and body, using FinBERT model, predict the sentiment of a certain post."""
import re
import pandas as pd
import yaml
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.nn.functional import softmax
from tqdm import tqdm
import html

def load_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file.
    - Args: file_path (str): The path to the CSV file containing the post data.
    - Returns: pd.DataFrame: A DataFrame containing the post data.
    """
    return pd.read_csv(file_path)


def normalize_aliases(text: str, ticker_aliases: dict) -> str:
    """Replace aliases in the text with their corresponding ticker symbols.
    Args:
        text (str): The input text to be normalized.
        ticker_aliases (dict): A dictionary where keys are ticker symbols and values are lists of aliases.
    Returns:
        str: The normalized text with aliases replaced by ticker symbols.
    """
    for ticker, aliases in ticker_aliases.items():
        for alias in aliases:
            pattern = r'\b' + re.escape(alias) + r'\b'
            text = re.sub(pattern, ticker, text, flags=re.IGNORECASE)
    return text


def preprocess(df: pd.DataFrame, ticker_aliases: dict) -> pd.DataFrame:
    """
    Preprocess the text by cleaning and normalizing it.
    Args:
        df (pd.DataFrame): The input DataFrame containing the post data.
        ticker_aliases (dict): A dictionary where keys are ticker symbols and values are lists of aliases.
    Returns:
        pd.DataFrame: The cleaned and preprocessed DataFrame.
    """

    def clean_text(text: str) -> str:
        text = html.unescape(text)
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'\$([A-Za-z]+)', r'\1', text)
        text = normalize_aliases(text, ticker_aliases)
        text = re.sub(r'(.)\1{2,}', r'\1\1', text)
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    df['text'] = df['text'].apply(clean_text)

    return df



def finbert_sentiment(
    df: pd.DataFrame,
    text_col: str = "text",
    batch_size: int = 32,
    model_name: str = "ProsusAI/finbert"
) -> pd.DataFrame:
    """Predict the sentiment of the text using the FinBERT model.
    Args:
        df (pd.DataFrame): The input DataFrame containing the post data.
        text_col (str): The name of the column containing the text to be analyzed.
        batch_size (int): The number of samples to process in each batch.
        model_name (str): The name of the pre-trained FinBERT model to use for sentiment analysis.
    Returns:
        pd.DataFrame: The input DataFrame with additional columns for sentiment probabilities, predicted sentiment,
        and confidence scores.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    model.to(device)
    model.eval()

    texts = df[text_col].fillna("").tolist()

    all_probs = []

    for i in tqdm(range(0, len(texts), batch_size), desc="FinBERT inference"):

        batch = texts[i:i+batch_size]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        probs = softmax(outputs.logits, dim=1)

        all_probs.append(probs.cpu())

    all_probs = torch.cat(all_probs, dim=0).numpy()

    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

    prob_df = pd.DataFrame(
        all_probs,
        columns=[f"prob_{label}" for label in labels]
    )

    df = df.reset_index(drop=True)
    df = pd.concat([df, prob_df], axis=1)
    df["sentiment"] = prob_df.idxmax(axis=1).str.replace("prob_", "")
    df["confidence"] = prob_df.max(axis=1)

    return df



def main() -> None:
    """Main function to execute the sentiment analysis on posts."""
    
    with open("../config.yaml", "r") as f:
        config = yaml.safe_load(f)

    PATHS_PROCESSED = config["data"]["processed"]["reddit"]["posts"]["sentiment"]
    OUTPUT_PATH = config["data"]["processed"]["reddit"]["posts"]["sentiment_predicted"]
    TICKER_ALIASES = {
        ticker: data["aliases"]
        for ticker, data in config["stock_selection"].items()
    }


    df_sentiment = load_data(PATHS_PROCESSED)
    df_preprocessed = preprocess(df_sentiment, TICKER_ALIASES)

    df_predicted = finbert_sentiment(df_preprocessed)


    df_predicted.to_csv(OUTPUT_PATH, index=False)

    print(df_predicted.head())

    return None



if __name__ == "__main__":
    main()