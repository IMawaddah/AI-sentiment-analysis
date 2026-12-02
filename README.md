# AI Sentiment Analysis

A BERT-based sentiment analysis system that classifies product reviews as **Negative**, **Neutral** or **Positive**, served through a small FastAPI application with a web dashboard.

This is a team project. This repository is a fork of the team repository: [manar321R/AI-sentiment-analysis](https://github.com/manar321R/AI-sentiment-analysis).

## Features

- Fine-tuned `bert-base-uncased` model for 3-class sentiment classification
- Text preprocessing pipeline (HTML and emoji removal, lowercasing, whitespace normalization)
- REST API for single reviews and for batch prediction from a CSV file
- Web dashboard that shows the sentiment distribution with Chart.js
- CI/CD pipeline with GitHub Actions (install, unit tests, validation, deploy gate)
- Docker image ready for Hugging Face Spaces

## Project structure

```
.
├── MANAR_data_loading.py        # Step 1: load and prepare the dataset (Google Colab)
├── Lamar_data_preprocessing.py  # Step 1: text preprocessing and data splitting
├── samiyah_model_setup.py       # Step 2: training setup and data loaders
├── Mawadda_training.py          # Step 2: BERT fine-tuning
├── WareefSaad_inference.py      # Step 3: inference and evaluation
├── Toleen_evaluation.py         # Validation script used by the CI/CD pipeline
├── evaluation/                  # Test-set evaluation script and results
├── Deployment/                  # FastAPI app, dashboard (index.html) and Dockerfile
├── tests/                       # Unit tests and load test
├── .github/workflows/           # CI/CD pipeline
└── requirements.txt
```

The numbered steps (data loading, preprocessing, training, inference) were written as Google Colab notebooks exported to `.py` files, so they expect to run in Colab with Google Drive mounted.

## Results

The fine-tuned model was evaluated on a held-out test set of **15,000 reviews** from the Amazon *Cell Phones & Accessories* dataset ([Kaggle: abirpaul/amazon-reviews-cell-phones-and-accessories](https://www.kaggle.com/datasets/abirpaul/amazon-reviews-cell-phones-and-accessories)).

| Metric | Score |
|---|---|
| Accuracy | **88.55%** |
| Macro precision | 78.73% |
| Macro recall | 81.88% |
| Macro F1 | **79.76%** |
| Weighted F1 | 89.16% |

Per-class results:

| Class | Precision | Recall | F1 | Test reviews |
|---|---|---|---|---|
| Negative | 0.8995 | 0.8346 | 0.8658 | 3,537 |
| Neutral | 0.5015 | 0.6896 | 0.5807 | 1,469 |
| Positive | 0.9608 | 0.9324 | 0.9464 | 9,994 |

![Confusion matrix on the test set](evaluation/results/confusion_matrix.png)

The model separates positive and negative reviews well. Neutral (3-star) reviews are the hardest class: 17.0% of them are predicted as positive and 14.0% as negative.

**How the test set was built.** The first 100,000 non-empty reviews of `Cell_Phones_and_Accessories.json` were labelled from the star rating (4–5 = Positive, 3 = Neutral, 1–2 = Negative), cleaned with the same preprocessing as training, and split 70/15/15 with a stratified split (`random_state=42`). The test split is the same 15% the model never saw during training.

To reproduce (CPU is enough, about an hour for the full test set):

```bash
python evaluation/evaluate.py path/to/Cell_Phones_and_Accessories.json path/to/sentiment_bert_model_best evaluation/results
python evaluation/plot_confusion_matrix.py evaluation/results/metrics.json evaluation/results/confusion_matrix.png
```

The raw numbers are in [`evaluation/results/metrics.json`](evaluation/results/metrics.json) and [`evaluation/results/classification_report.txt`](evaluation/results/classification_report.txt).

## Getting started

```bash
git clone https://github.com/IMawaddah/AI-sentiment-analysis.git
cd AI-sentiment-analysis
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the API

The trained model is not stored in this repository because of its size. Place the fine-tuned model folder (`sentiment_bert_model_best`) next to `Deployment/main.py`, then run:

```bash
cd Deployment
uvicorn main:app --host 0.0.0.0 --port 7860
```

Open `http://localhost:7860` for the dashboard.

### API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Web dashboard |
| `POST` | `/predict` | Upload a CSV file (the first column is used as the review text) and get the sentiment distribution plus the first 20 predictions |
| `POST` | `/predict_text` | Send `{"text": "..."}` and get `{"sentiment": "Positive"}` |

Example:

```bash
curl -X POST http://localhost:7860/predict_text \
  -H "Content-Type: application/json" \
  -d '{"text": "Great phone case, fits perfectly!"}'
```

### Run the tests

```bash
python -m pytest tests/test_pipeline.py -v
```

### Docker

```bash
cd Deployment
docker build -t sentiment-api .
docker run -p 7860:7860 sentiment-api
```

## Tech stack

Python, PyTorch, Hugging Face Transformers, FastAPI, scikit-learn, pandas, Chart.js, Docker, GitHub Actions.

## Team

Developed by a team of students; see the [contributors page](https://github.com/manar321R/AI-sentiment-analysis/graphs/contributors) of the team repository for everyone who took part.
