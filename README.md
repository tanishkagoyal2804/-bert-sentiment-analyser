# 💬 BERT Sentiment Analyser

A sentiment analysis web app built with fine-tuned DistilBERT on the IMDB movie reviews dataset. Classifies text as Positive or Negative with a confidence score.

---

## Results

| Metric    | Score |
|-----------|-------|
| Accuracy  | 93%   |
| F1-score  | 0.93  |
| Precision | 0.93  |
| Recall    | 0.93  |
| Dataset   | IMDB (25,000 reviews) |

---

## Features

- Single review analysis with confidence score
- Batch CSV upload and analysis
- Download results as CSV
- Real-time prediction

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| HuggingFace Transformers | DistilBERT model |
| PyTorch | Deep learning backend |
| Streamlit | Web interface |
| IMDB Dataset | Training data |

---

## Project Structure

```
bert-sentiment-analyser/
├── app.py            ← Streamlit web app
├── train.py          ← Model fine-tuning script
├── model_eval.py     ← Evaluation and metrics
├── requirements.txt  ← Dependencies
└── README.md
```

---

## How to Run Locally

**Step 1 — Clone the repo**
```bash
git clone https://github.com/tanishkagoyal2804/-bert-sentiment-analyser
cd bert-sentiment-analyser
```

**Step 2 — Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

**Step 3 — Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 4 — Run the app**
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## Model Details

- **Base model:** distilbert-base-uncased
- **Task:** Binary sentiment classification (Positive / Negative)
- **Training data:** IMDB Movie Reviews (25,000 samples)
- **Epochs:** 3
- **Batch size:** 32
- **Learning rate:** 2e-5
- **Framework:** HuggingFace Transformers + PyTorch

---

## Screenshots

> Add screenshots of your running app here after deployment

---

## Built By

**Tanishka Goyal**  
MCA (Artificial Intelligence) — Parul University, Vadodara  
