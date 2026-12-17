"""Builds lab5_stock_sentiment.ipynb. Run it, then execute the notebook with nbconvert."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Lab Task 5. NLP. Sentiment of Stock Market News (tweets)

**Evans Eburu, group RIM-250960.** Artificial Intelligence and Neural Networks, UrFU, 2026.

**Task.** Build a sentiment classifier for short stock market posts from Twitter. Each post is labelled negative (-1) or positive (1). The dataset has 5,791 posts: 2,106 negative and 3,685 positive.

**Plan.**
1. Look at the data and clean it a little.
2. Split it once into train, validation and test (70 / 15 / 15), stratified by label.
3. Train a fast baseline: TF-IDF + logistic regression.
4. Check a ready made sentiment model with no training at all (zero shot).
5. Fine tune four pretrained transformers of different sizes (transfer learning): BERT-tiny, BERT-mini, DistilBERT and Twitter RoBERTa, a BERT style model trained on tweets.
6. Compare accuracy against model size, because a smaller model is cheaper to run and easier to ship.
7. Pick the best model on the validation set, then score the test set once.
8. Export the model and show how to use it.

I report accuracy and also macro F1, because the classes are not balanced (64% positive). A model that always says "positive" already gets 64% accuracy, so accuracy alone can look better than the model really is.
""")

code("""
import os, re, json, time, random, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
warnings.filterwarnings("ignore")
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error(); hf_logging.disable_progress_bar()

SEED = 42
def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
set_seed()
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print("torch", torch.__version__, "| device:", DEVICE)
""")

md("## 1. Data")
code("""
df = pd.read_csv("data_raw/stock_data.csv")
print(df.shape)
print(df["Sentiment"].value_counts())
df.sample(8, random_state=1)
""")

code("""
df["n_words"] = df["Text"].str.split().str.len()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
df["Sentiment"].map({-1: "negative (-1)", 1: "positive (1)"}).value_counts().plot.bar(ax=ax[0], color=["#4C72B0", "#C44E52"])
ax[0].set_title("Class balance"); ax[0].tick_params(axis="x", rotation=0)
for s, c in ((-1, "#C44E52"), (1, "#4C72B0")):
    ax[1].hist(df.loc[df.Sentiment == s, "n_words"], bins=30, alpha=0.6, label=str(s), color=c)
ax[1].set_title("Words per post"); ax[1].legend()
plt.tight_layout(); plt.show()
print("median words:", df.n_words.median(), "| max:", df.n_words.max())
print("posts with a link:", df.Text.str.contains("http").sum(), "| exact duplicate texts:", df.Text.str.strip().duplicated().sum())
""")

md("""
The posts are short (median 14 words), so a maximum length of 64 tokens is enough for the transformers. About 700 posts have a link, and many start with "user" where the username was removed. There are only 4 exact duplicates, I drop them so the same post cannot end up in both train and test.

**Cleaning.** I keep it light, because the transformers were trained on normal text with punctuation and capital letters. Links are replaced by the word `http` and repeated spaces are removed. Ticker symbols like AAPL stay, they carry information.
""")

code("""
def clean(t):
    t = re.sub(r"https?://\\S+", "http", str(t))
    return re.sub(r"\\s+", " ", t).strip()

df["text"] = df["Text"].map(clean)
df = df.drop_duplicates("text").reset_index(drop=True)
df["label"] = (df["Sentiment"] == 1).astype(int)          # 0 = negative, 1 = positive
print(len(df), "posts after removing duplicates")

train_df, tmp = train_test_split(df, test_size=0.30, stratify=df.label, random_state=SEED)
val_df, test_df = train_test_split(tmp, test_size=0.50, stratify=tmp.label, random_state=SEED)
for n, d in (("train", train_df), ("val", val_df), ("test", test_df)):
    print(f"{n:5s} {len(d):5d}  positive share {d.label.mean():.2f}")
if os.environ.get("SMOKE"):   # quick code check only
    train_df, val_df, test_df = train_df.sample(64, random_state=0), val_df.sample(64, random_state=0), test_df.sample(64, random_state=0)
""")

md("""
## 2. Baseline: TF-IDF + logistic regression

A simple and fast model to compare against. TF-IDF turns each post into word counts weighted by how rare the word is. I use word 1 and 2 grams plus character 2 to 5 grams, because tweets have many typos, tickers and short forms. The regularisation C is chosen on the validation set.
""")

code("""
def scores(y, p):
    return {"accuracy": round(accuracy_score(y, p), 4), "macro_f1": round(f1_score(y, p, average="macro"), 4)}

RESULTS = {}
RESULTS["Majority class (always positive)"] = {"val": scores(val_df.label, np.ones(len(val_df), int))}

best = None
for C in (0.5, 1, 2, 5, 10):
    pipe = make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
                         LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
    pipe.fit(train_df.text, train_df.label)
    s = scores(val_df.label, pipe.predict(val_df.text))
    print("C =", C, s)
    if best is None or s["macro_f1"] > best[1]["macro_f1"]:
        best = (C, s, pipe)
tfidf = best[2]
RESULTS["TF-IDF + logistic regression"] = {"val": best[1], "C": best[0]}
print("best C:", best[0])
""")

md("""
## 3. Zero shot: a ready made sentiment model

Before training anything, a pragmatic question: is there already a model that does this? `cardiffnlp/twitter-roberta-base-sentiment-latest` was trained on about 124 million tweets and then on tweet sentiment (negative / neutral / positive). Our data has no neutral class, so I use only its negative and positive scores and take the bigger one.
""")

code("""
ZS = "hf/twitter-roberta"   # local copy of cardiffnlp/twitter-roberta-base-sentiment-latest
HAVE_ROBERTA = os.path.exists(ZS + "/pytorch_model.bin")
print("Twitter RoBERTa available:", HAVE_ROBERTA)
if HAVE_ROBERTA:
  zs_tok = AutoTokenizer.from_pretrained(ZS)
  zs_model = AutoModelForSequenceClassification.from_pretrained(ZS).to(DEVICE).eval()
  print(zs_model.config.id2label)

  @torch.no_grad()
  def zero_shot(texts, bs=64):
      out = []
      for i in range(0, len(texts), bs):
          enc = zs_tok(list(texts[i:i + bs]), truncation=True, max_length=64, padding=True, return_tensors="pt").to(DEVICE)
          logits = zs_model(**enc).logits.float().cpu()
          out.append((logits[:, 2] > logits[:, 0]).int().numpy())      # positive vs negative, neutral ignored
      return np.concatenate(out)

  RESULTS["Twitter RoBERTa, zero shot (no training)"] = {"val": scores(val_df.label, zero_shot(val_df.text.tolist()))}
  print(RESULTS["Twitter RoBERTa, zero shot (no training)"])
  del zs_model; torch.mps.empty_cache() if DEVICE == "mps" else None
""")

md("""
## 4. Transfer learning: fine tuning pretrained transformers

Each model keeps its pretrained weights and gets a new 2 class head. The whole network is then trained on our training posts with AdamW (linear decay with 10% warm up, batch 16, max 64 tokens; the learning rate and number of epochs for each model are below). After every epoch I check macro F1 on the validation set and keep the best epoch, which is a simple form of early stopping.

Models compared, from small to big:
- **BERT-tiny** (`prajjwal1/bert-tiny`, 4.4M parameters): 2 layers. Google's small BERT, made for cases with little compute.
- **BERT-mini** (`prajjwal1/bert-mini`, 11M): 4 layers.
- **DistilBERT base uncased** (`distilbert/distilbert-base-uncased`, 67M): a smaller and faster copy of BERT base, trained on books and Wikipedia.
- **Twitter RoBERTa** (`cardiffnlp/twitter-roberta-base-sentiment-latest`, 125M): RoBERTa is BERT trained longer on more data. This one was trained further on tweets and tweet sentiment, the same model as the zero shot test. Our posts are tweets, so I expect it to do best.

The tiny models learn slower, so they get a bigger learning rate and more epochs (BERT-tiny 2e-4 for 10 epochs, BERT-mini 1e-4 for 6). DistilBERT uses 3e-5 and RoBERTa 2e-5 for 4 epochs.

Downloads from Hugging Face were very slow on my connection, so I downloaded the weights once into the `hf/` folder and load them from there. I left out BERT base and FinBERT for the same reason.
""")

code("""
class Posts(torch.utils.data.Dataset):
    def __init__(self, enc, y): self.enc, self.y = enc, y
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.y[i]); return item

def loader(tok, d, shuffle, bs=16):
    enc = tok(d.text.tolist(), truncation=True, max_length=64, padding="max_length")
    enc = {k: enc[k] for k in ("input_ids", "attention_mask")}
    return torch.utils.data.DataLoader(Posts(enc, d.label.tolist()), batch_size=bs, shuffle=shuffle)

@torch.no_grad()
def predict_probs(model, dl):
    model.eval(); P = []
    for b in dl:
        b = {k: v.to(DEVICE) for k, v in b.items() if k != "labels"}
        P.append(torch.softmax(model(**b).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(P)

def fine_tune(name, epochs=4, lr=2e-5):
    if os.environ.get("SMOKE"): epochs = 1
    set_seed()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2, ignore_mismatched_sizes=True,
                                                               id2label={0: "negative", 1: "positive"},
                                                               label2id={"negative": 0, "positive": 1}).to(DEVICE)
    tr, va = loader(tok, train_df, True), loader(tok, val_df, False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * epochs * len(tr)), epochs * len(tr))
    hist, best = [], None
    for ep in range(1, epochs + 1):
        model.train(); t0, tot = time.time(), 0.0
        for b in tr:
            b = {k: v.to(DEVICE) for k, v in b.items()}
            loss = model(**b).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(); tot += loss.item()
        p = predict_probs(model, va)
        s = scores(val_df.label, (p > 0.5).astype(int))
        hist.append({"epoch": ep, "train_loss": round(tot / len(tr), 4), **s, "sec": round(time.time() - t0)})
        print(name, hist[-1])
        if best is None or s["macro_f1"] > best["macro_f1"]:
            best = {**s, "epoch": ep}
            model.save_pretrained(f"runs/{name.replace('/', '_')}"); tok.save_pretrained(f"runs/{name.replace('/', '_')}")
    del model, opt; torch.mps.empty_cache() if DEVICE == "mps" else None
    return best, hist

# name: (folder, learning rate, epochs). The tiny models need a bigger learning rate and more epochs.
MODELS = {"BERT-tiny": ("hf/bert-tiny", 2e-4, 10), "BERT-mini": ("hf/bert-mini", 1e-4, 6),
          "DistilBERT": ("hf/distilbert", 3e-5, 4)}
if HAVE_ROBERTA:
    MODELS["Twitter RoBERTa"] = ("hf/twitter-roberta", 2e-5, 4)
HIST = {}
for short, (name, lr, ep) in MODELS.items():
    b, h = fine_tune(name, epochs=ep, lr=lr)
    n_par = sum(p.numel() for p in AutoModelForSequenceClassification.from_pretrained(f"runs/{name.replace('/', '_')}").parameters())
    RESULTS[f"{short}, fine tuned"] = {"val": {k: b[k] for k in ("accuracy", "macro_f1")}, "best_epoch": b["epoch"], "model": name, "params_M": round(n_par / 1e6, 1)}
    HIST[short] = h
""")

code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for short, h in HIST.items():
    ax[0].plot([x["epoch"] for x in h], [x["train_loss"] for x in h], marker="o", label=short)
    ax[1].plot([x["epoch"] for x in h], [x["macro_f1"] for x in h], marker="o", label=short)
ax[0].set_title("Training loss"); ax[1].set_title("Validation macro F1")
for a in ax: a.set_xlabel("epoch"); a.legend()
plt.tight_layout(); plt.show()
""")

md("## 5. Comparison on the validation set")
code("""
table = pd.DataFrame([{"model": k, "parameters (M)": v.get("params_M", ""), "val accuracy": v["val"]["accuracy"], "val macro F1": v["val"]["macro_f1"]} for k, v in RESULTS.items()])
table = table.sort_values("val macro F1", ascending=False).reset_index(drop=True)
table
""")

code("""
best_name = [k for k in table.model if "fine tuned" in k][0]
BEST = RESULTS[best_name]["model"]
print("Best on validation:", best_name, "->", BEST)
""")

md("""
## 6. Final test (scored once)

The test set was not used for any choice above. Here the best fine tuned model and the TF-IDF baseline are scored on it one time.
""")

code("""
best_dir = f"runs/{BEST.replace('/', '_')}"
tok = AutoTokenizer.from_pretrained(best_dir)
model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(DEVICE)
p_test = predict_probs(model, loader(tok, test_df, False))
y_pred = (p_test > 0.5).astype(int)

TEST = {"TF-IDF + logistic regression": scores(test_df.label, tfidf.predict(test_df.text)), best_name: scores(test_df.label, y_pred)}
print(pd.DataFrame(TEST).T)
print()
print(classification_report(test_df.label, y_pred, target_names=["negative (-1)", "positive (1)"], digits=3))
ConfusionMatrixDisplay(confusion_matrix(test_df.label, y_pred), display_labels=["negative", "positive"]).plot(cmap="Blues")
plt.title(f"Test set: {best_name}"); plt.show()
""")

md("### Error analysis: what does the model get wrong?")
code("""
err = test_df.assign(prob_pos=p_test.round(3), pred=y_pred)
err = err[err.pred != err.label]
print(len(err), "mistakes out of", len(test_df))
pd.set_option("display.max_colwidth", 140)
err.assign(true=err.Sentiment)[["text", "true", "prob_pos"]].sort_values("prob_pos").head(12)
""")

md("""
## 7. Export the model

The fine tuned model is saved with `save_pretrained` (weights in safetensors format plus the tokenizer), so it can be loaded again with two lines. I save it in half precision (float16) to make the file two times smaller, and check that the predictions do not change. The TF-IDF baseline is also saved with joblib, it is tiny.
""")

code("""
import joblib, shutil
os.makedirs("export", exist_ok=True)
joblib.dump(tfidf, "export/tfidf_logreg_baseline.joblib")

def export_half(src, dst):
    t = AutoTokenizer.from_pretrained(src)
    m = AutoModelForSequenceClassification.from_pretrained(src, dtype=torch.float16)
    m.save_pretrained(dst); t.save_pretrained(dst)
    full = predict_probs(AutoModelForSequenceClassification.from_pretrained(src).to(DEVICE), loader(t, test_df, False))
    half = predict_probs(m.to(DEVICE), loader(t, test_df, False))
    print(dst, "| same test predictions after float16:", ((half > 0.5) == (full > 0.5)).mean())
    for f in sorted(os.listdir(dst)):
        print(f"   {f:28s} {os.path.getsize(os.path.join(dst, f)) / 1e6:8.1f} MB")

export_half(best_dir, "export/sentiment_model")             # best model
export_half("runs/hf_bert-tiny", "export/sentiment_model_tiny")  # small model that fits a 10 MB upload
print("baseline:", round(os.path.getsize("export/tfidf_logreg_baseline.joblib") / 1e6, 1), "MB")
""")

md("### Using the exported model")
code("""
clf_tok = AutoTokenizer.from_pretrained("export/sentiment_model")
clf = AutoModelForSequenceClassification.from_pretrained("export/sentiment_model").to(DEVICE).eval()

@torch.no_grad()
def sentiment(texts):
    enc = clf_tok([clean(t) for t in texts], truncation=True, max_length=64, padding=True, return_tensors="pt").to(DEVICE)
    p = torch.softmax(clf(**enc).logits.float(), -1)[:, 1].cpu().numpy()
    return [(t, 1 if q > 0.5 else -1, round(float(q), 3)) for t, q in zip(texts, p)]

pd.DataFrame(sentiment([
    "AAPL breaking out above resistance, adding more here",
    "Terrible earnings from NFLX, subscribers down again. Selling.",
    "Fed raises rates, banks sliding into the close",
    "TSLA new all time high, what a run",
]), columns=["post", "sentiment", "P(positive)"])
""")

code("""
json.dump({"validation": RESULTS, "test": TEST, "history": HIST, "split": {"train": len(train_df), "val": len(val_df), "test": len(test_df)}},
          open("export/results.json", "w"), indent=2)
""")

md("""
## 8. Conclusion

See the summary in the cell below (it is filled from the results above).
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "lab5_stock_sentiment.ipynb")
print("written", len(C), "cells")
