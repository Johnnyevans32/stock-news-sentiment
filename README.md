# Stock market tweet sentiment (Lab Task 5, NLP)

Sentiment classifier for short stock market posts from Twitter: negative (-1) or positive (1). 5,791 posts, 36% negative.
Artificial Intelligence and Neural Networks, UrFU, 2026. Evans Eburu, group RIM-250960.

## Results

Split 70 / 15 / 15, stratified, seed 42. The model was chosen on validation, and the test set was scored once.

| Model | Val accuracy | Val macro F1 |
|---|---|---|
| Twitter RoBERTa, fine tuned (125M) | 0.826 | **0.810** |
| TF-IDF + logistic regression | 0.817 | 0.801 |
| BERT-mini, fine tuned (11M) | 0.812 | 0.791 |
| DistilBERT, fine tuned (67M) | 0.805 | 0.787 |
| BERT-tiny, fine tuned (4.4M) | 0.789 | 0.774 |
| Twitter RoBERTa, zero shot | 0.728 | 0.699 |

Test set, fine tuned Twitter RoBERTa: **accuracy 0.839, macro F1 0.822**.

## Files

- `lab5_stock_sentiment.ipynb`: the full notebook with outputs (data, baseline, zero shot, fine tuning, test, error analysis, export).
- `build_nb.py`: the script I used to write the notebook cells.
- Model files are in the [v1.0 release](../../releases/tag/v1.0):
  - `sentiment_model_roberta_fp16.zip.part_00` to `part_10`: best model (fine tuned Twitter RoBERTa, float16, 249 MB). My upload kept timing out, so it is split into 11 parts. Join them with `cat sentiment_model_roberta_fp16.zip.part_* > sentiment_model_roberta_fp16.zip` and unzip.
  - `sentiment_model_tiny_fp16.zip`: BERT-tiny (8.8 MB)
  - `tfidf_logreg_baseline.joblib`: baseline (1.1 MB)

## Use

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
tok = AutoTokenizer.from_pretrained("sentiment_model")
model = AutoModelForSequenceClassification.from_pretrained("sentiment_model").eval()
enc = tok(["AAPL breaking out, adding more here"], return_tensors="pt")
p = torch.softmax(model(**enc).logits.float(), -1)[0, 1].item()
print(1 if p > 0.5 else -1, round(p, 3))
```

The dataset was given by the course (`stock_data.csv`, columns Text and Sentiment) and is not included here.
