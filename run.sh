#!/usr/bin/env bash
set -euo pipefail

echo "PIPELINE STARTED"

# 1. Prepare environment
echo "[1/2] Preparing environment..."

# change to script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# create virtual environment if it doesn't exist
VENV_DIR="venv"
if [ ! -d "$VENV_DIR" ]; then
echo "Creating virtual environment..."
python3 -m venv "$VENV_DIR"
fi

# check for .env file
if [ ! -f ".env" ]; then
echo "ERROR: .env file not found"d 
echo "Please create .env file with OPENAI_API_KEY"
exit 1
fi

# load environment variables safely
set -a
source .env
set +a

# activate virtual environment
source "$VENV_DIR/bin/activate"

# upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# install dependencies
echo "Installing requirements..."
pip install -r requirements.txt

# helper function for notebooks
run_notebook () {
echo "Running notebook: $1"
python -m jupyter nbconvert 
--to notebook 
--execute "$1" 
--inplace 
--ExecutePreprocessor.timeout=-1
}

# helper function for scripts
run_script () {
echo "Running script: $1"
python "$1"
}

echo "[2/2] Running pipeline..."

# notebooks
run_notebook notebooks/ticker_exploration.ipynb

# scripts
run_script src/preprocess_posts.py
run_script src/finance_data_preparation.py

# notebooks
run_notebook notebooks/processed_posts_analysis.ipynb
run_notebook notebooks/yahoo_price.ipynb

# scripts
run_script src/FinBERT.py

# notebooks
run_notebook notebooks/FinBERT_predict.ipynb

# scripts
run_script src/data_annotation.py
run_script src/FT_FinBERT.py

# notebooks
run_notebook notebooks/FT_FinBERT_predict.ipynb

# scripts
run_script src/sentiment_modeling.py

# notebooks
run_notebook notebooks/feature_analysis.ipynb

# scripts
run_script src/return_models.py

# notebooks
run_notebook notebooks/return_model_predict_analysis.ipynb

echo "PIPELINE FINISHED SUCCESSFULLY"
