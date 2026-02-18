import yaml
import pandas as pd
from datasets import Dataset
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from FinBERT import preprocess, normalize_aliases
from torch.utils.data import DataLoader


def fine_tune_finbert(df_train: pd.DataFrame, MODEL_NAME: str, MODEL_PATH: str) -> tuple:
    """Fine-tunes the FinBERT model on the provided training dataset.
    Args:
        df_train (pd.DataFrame): The training dataset containing 'text' and 'label'
    Returns:
        model: The fine-tuned FinBERT model.
        tokenizer: The tokenizer used for fine-tuning.
        trainer: The Trainer object used for training, which contains training logs and metrics.
    """
    df_train = df_train.copy()
    label_map = {
        "negative": 0,
        "neutral": 1,
        "positive": 2
    }

    df_train["label"] = df_train["label"].map(label_map)
    df_train = df_train.dropna(subset=["label"])
    df_train["label"] = df_train["label"].astype(int)
    df_train["text"] = "Ticker: " + df_train["ticker"] + ". Text: " + df_train["text"]


    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataset = Dataset.from_pandas(df_train, preserve_index=False)
    dataset = dataset.train_test_split(test_size=0.1, seed=321)

    train_dataset = dataset["train"]
    val_dataset = dataset["test"]

    def tokenize(example):
        return tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=256
        )

    train_dataset = train_dataset.map(tokenize, batched=True)
    val_dataset = val_dataset.map(tokenize, batched=True)


    train_dataset = train_dataset.rename_column("label", "labels")
    val_dataset = val_dataset.rename_column("label", "labels")


    columns = ["input_ids", "attention_mask", "labels"]

    train_dataset.set_format(
        type="torch",
        columns=columns,
    )

    val_dataset.set_format(
        type="torch",
        columns=columns,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=df_train["label"].nunique()
    )

    device = torch.device("cpu")
    model.to(device)


    training_args = TrainingArguments(
        output_dir=MODEL_PATH,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_dir="./logs",
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )
    trainer.train()
    
    trainer.save_model(MODEL_PATH)
    tokenizer.save_pretrained(MODEL_PATH)

    return model, tokenizer, trainer


def predict_finbert(df: pd.DataFrame, MODEL_PATH: str):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    
    device = torch.device("cpu")
    model.to(device)

    df["text"] = "Ticker: " + df["ticker"] + ". Text: " + df["text"]
    dataset = Dataset.from_pandas(df, preserve_index=False)

    def tokenize(example):
        return tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=256
        )
    
    dataset = dataset.map(tokenize, batched=True)
    dataset.set_format("torch", columns=["input_ids", "attention_mask"])
   
    predictions = []
    prob_negative = []
    prob_neutral = []
    prob_positive = []

    loader = DataLoader(dataset, batch_size=32)
    with torch.no_grad():

        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"]
            )


            probs = torch.softmax(outputs.logits, dim=1)

            preds = torch.argmax(probs, dim=1)

            predictions.extend(preds.tolist())

            prob_negative.extend(probs[:,0].tolist())
            prob_neutral.extend(probs[:,1].tolist())
            prob_positive.extend(probs[:,2].tolist())



    id2label = {
        0: "negative",
        1: "neutral",
        2: "positive"
    }

    df["predicted_label"] = [id2label[p] for p in predictions]
    df["prob_negative"] = prob_negative
    df["prob_neutral"] = prob_neutral
    df["prob_positive"] = prob_positive

    return df



def load_train_test(train_path:str, test_path:str, metadata_path:str) -> tuple:
    """Loads the training and testing datasets from the specified paths.
    Args:
        train_path (str): Path to the training dataset.
        test_path (str): Path to the testing dataset.
        metadata_path (str): Path to the metadata file.
    Returns:
        tuple: A tuple containing the training and testing DataFrames.
    """

    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    df_metadata = pd.read_csv(metadata_path)

    df_test = df_test.merge(
        df_metadata[["id", "ticker"]],
        on="id",
        how="inner"
    )

    return df_train, df_test



def main()->None:
    with open("../config.yaml", "r") as f:
        config = yaml.safe_load(f)

    TRAIN_PATH = config["data"]["processed"]["reddit"]["posts"]["train"]
    TEST_PATH = config["data"]["processed"]["reddit"]["posts"]["test"]
    OUTPUT_PATH = config["data"]["processed"]["reddit"]["posts"]["FT_sentiment_predicted"]
    MODEL_PATH = config["model"]["finbert"]["path"]
    MODEL_NAME = config["model"]["finbert"]["name"]
    METADATA_PATH = config["data"]["processed"]["reddit"]["posts"]["metadata"]
    TICKER_ALIASES = {
        ticker: data["aliases"]
        for ticker, data in config["stock_selection"].items()
    }

    df_train, df_test = load_train_test(TRAIN_PATH, TEST_PATH, METADATA_PATH)

    df_train = preprocess(df_train, TICKER_ALIASES)
    df_test = preprocess(df_test, TICKER_ALIASES)

    fine_tune_finbert(df_train, MODEL_NAME, MODEL_PATH)

    df_train.drop(columns=["label"], inplace=True)
    df_full = pd.concat([df_train, df_test], ignore_index=True)
    
    predictions = predict_finbert(df_full, MODEL_PATH)
    predictions.to_csv(OUTPUT_PATH, index=False)

    return None


if __name__ == "__main__":
    main()