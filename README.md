## Abstract

This project investigates whether social media sentiment can help predict stock market returns. Using Reddit posts from finance-related communities (r/wallstreetbets, r/stocks, and r/investing) and historical price data from Yahoo Finance, a complete pipeline is developed for data preprocessing, sentiment analysis, and return prediction.

Sentiment is extracted using the FinBERT model and further improved through fine-tuning on automatically annotated Reddit data. The resulting sentiment features are used to train machine learning models, including Linear Regression and LightGBM, to predict stock returns.

The repository provides a fully reproducible end-to-end pipeline, including data processing, sentiment modeling, feature engineering, and predictive analysis.


## Data Collection

Originally, data collection was intended to be performed using Reddit’s official API. However, due to changes in Reddit’s API access policies, significant restrictions were introduced that prevented the collection of sufficient historical data required for this study.

As a result, Reddit data was obtained using the publicly available Arctic Shift Reddit dataset download tool:

https://arctic-shift.photon-reddit.com/download-tool

Only post data (submissions) was used in this project. The dataset includes posts from the following subreddits:

* r/wallstreetbets
* r/stocks
* r/investing

covering the period from **2020-01-01 to 2023-01-01**.

The selection of stocks analyzed in this study was based on exploratory analysis conducted in `notebooks/ticker_exploration.ipynb`, which identified the most frequently mentioned stock tickers in the collected Reddit posts.

Based on this analysis, the final selection includes:

* Apple (AAPL)
* Tesla (TSLA)
* GameStop (GME)
* AMC Entertainment (AMC)
* S&P 500 ETF (SPY)

These assets were selected due to their high mention frequency and relevance to retail investor discussions, providing a suitable dataset for sentiment analysis and stock return prediction.

---

## Data Setup Instructions

To reproduce the experiment, the Reddit data must be downloaded manually from the Arctic Shift download tool and placed in the following directory:

```
data/raw/reddit/<subreddit_name>/<file_name>.jsonl
```

For example:

```
data/raw/reddit/wallstreetbets/r_wallstreetbets_posts_3Y.jsonl
data/raw/reddit/stocks/r_stocks_posts_3Y.jsonl
data/raw/reddit/investing/r_investing_posts_3Y.jsonl
```

Ensure naming matches structure in `config.yaml`.

**Important requirements:**

* Files **must be in `.jsonl` (JSON Lines) format**
* Each subreddit must have its own folder
* Folder names must match those specified in `config.yaml`
* File names must match the naming conventions defined in `config.yaml`

The pipeline uses `config.yaml` to locate and load the Reddit datasets. Incorrect folder names, file names, or file formats may cause the pipeline to fail.

Ensure that all files are correctly placed before running the pipeline.

---

## Repository Structure

```
├── config.yaml 
├── data/
│   ├── raw/
│   ├── processed/
│   └── final_predictions/
├── models/
│   ├── finbert_reddit/
│   └── sentiment/
├── notebooks/
│   ├── ticker_exploration.ipynb
│   ├── processed_posts_analysis.ipynb
│   ├── yahoo_price.ipynb
│   ├── FinBERT_predict.ipynb
│   ├── FT_FinBERT_predict.ipynb
│   ├── feature_analysis.ipynb
│   └── return_model_predict_analysis.ipynb
├── src/
│   ├── preprocess_posts.py
│   ├── finance_data_preparation.py
│   ├── FinBERT.py
│   ├── FT_FinBERT.py
│   ├── data_annotation.py
│   ├── sentiment_modeling.py
│   └── return_models.py
├── run.sh
├── requirements.txt
└── README.md
```

---

## Repository Description

* **data/** – raw, processed, and final prediction datasets, including all intermediate data generated during the pipeline
* **models/** – fine-tuned FinBERT and machine learning models used for sentiment and return prediction
* **notebooks/** – exploratory analysis and evaluation notebooks covering different stages of the pipeline
* **src/** – core pipeline scripts for preprocessing, sentiment inference, annotation, fine-tuning, feature engineering, and return prediction
* **run.sh** – full pipeline execution script for reproducing the entire experiment
* **config.yaml** – configuration file containing paths, stock definitions, and pipeline parameters
* **requirements.txt** – list of required Python packages and versions

---

## OpenAI API Key Setup

The automatic labeling step (`src/data_annotation.py`) requires an OpenAI API key.

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your_api_key_here
```

Ensure that the `.env` file is **not committed to version control**.


## Workflow

The project is organized as a sequential pipeline for data processing, sentiment extraction, feature engineering, and return prediction.

Each Python script in the `src/` directory produces processed data files, trained models, or predictions, which are saved to the `data/processed/`, `data/final_predictions/`, or `models/` directories. The corresponding Jupyter notebooks in the `notebooks/` directory are used to explore, analyze, and evaluate the outputs generated at each stage of the pipeline.

The full workflow is automated in `run.sh` and consists of the following steps:

---

### 1. Ticker Exploration

**Notebook:**
`notebooks/ticker_exploration.ipynb`

**Purpose:**
Explores raw Reddit data and identifies the most frequently mentioned stock tickers. This step supports the selection of target stocks analyzed in the project.

---

### 2. Reddit Data Preprocessing

**Script:**
`src/preprocess_posts.py`

**Input:**
`data/raw/reddit/`

**Output:**
`data/processed/reddit/`

**Analysis notebook:**
`notebooks/processed_posts_analysis.ipynb`

**Description:**
Cleans and filters Reddit posts, extracts relevant content, and prepares the dataset for sentiment analysis.

---

### 3. Financial Data Preparation

**Script:**
`src/finance_data_preparation.py`

**Input:**
Yahoo Finance data

**Output:**
`data/raw/yahoofinance/` financial datasets

**Analysis notebook:**
`notebooks/yahoo_price.ipynb`

**Description:**
Downloads and processes historical stock price data and computes return-based features.

---

### 4. FinBERT Sentiment Inference

**Script:**
`src/FinBERT.py`

**Output:**
Sentiment predictions stored in `data/processed/reddit/`

**Analysis notebook:**
`notebooks/FinBERT_predict.ipynb`

**Description:**
Applies the pretrained FinBERT model to generate sentiment scores for Reddit posts.

---

### 5. GPT-based Data Annotation

**Script:**
`src/data_annotation.py`

**Output:**
Annotated dataset stored in `data/processed/reddit/`

**Description:**
Uses the OpenAI API to automatically label Reddit posts for supervised fine-tuning.

---

### 6. FinBERT Fine-Tuning

**Script:**
`src/FT_FinBERT.py`

**Output:**

`models/finbert_reddit/`
`data/processed/reddit/`

**Analysis notebook:**
`notebooks/FT_FinBERT_predict.ipynb`

**Description:**
Fine-tunes FinBERT on the annotated Reddit dataset to improve domain-specific sentiment prediction and does inference on the processed Reddit data.

---

### 7. Sentiment Feature Engineering and Modeling

**Script:**
`src/sentiment_modeling.py`

**Output:**

`data/processed/sentiment_features_v1.csv`

**Analysis notebook:**
`notebooks/feature_analysis.ipynb`

**Description:**
Aggregates sentiment scores and constructs predictive features for return modeling.

---

### 8. Return Prediction Modeling

**Script:**
`src/return_models.py`

**Output:**

`data/final_predictions/`

`models/sentiment/`

**Analysis notebook:**
`notebooks/return_model_predict_analysis.ipynb`

**Description:**
Trains machine learning models to predict stock returns using sentiment-based and baseline features and evaluates their performance, both using cross-validation and on a held-out test set.

---

## Summary

The pipeline follows this structure:

Raw data → preprocessing → sentiment extraction → FinBERT baseline → annotation → fine-tuning → feature engineering → prediction → analysis

Each processing step produces intermediate datasets or models, and each stage is accompanied by a notebook for analysis and validation.
