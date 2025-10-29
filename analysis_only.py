#!/usr/bin/env python3
"""
analysis_only.py  •  OFF-LINE PIPELINE: reply sentiment & relevance (no translation)

1. Reads `all_combined_tweets_utf8.csv` and `all_combined_replies_utf8.csv`
2. Joins replies to their tweets by tweet_id
3. Runs sentiment analysis on each reply using local XLM-RoBERTa
4. Detects relevance (Related/Unrelated) via token-overlap between tweet and reply
5. Prints each tweet+reply pair with reply sentiment & relevance
6. Saves `tweet_reply_sentiment.csv`
"""

import warnings
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModel,
    pipeline,
)

warnings.filterwarnings("ignore")

# ──────────────────────── 0 · CONFIG ──────────────────────────
XLMR_SENT_DIR  = "./xlmr.sentiment"              # local HF sentiment model
TWEETS_CSV     = "5856457891030680519_tweet.csv"
REPLIES_CSV    = "5856457891030680519_replies.csv"
OUTPUT_CSV     = "tweet_reply_sentiment.csv"

# ─────────────────── 1 · SENTIMENT SCORER (XLM-R) ───────────────────
LABEL_MAP = {"LABEL_0": "Negative", "LABEL_1": "Neutral", "LABEL_2": "Positive"}

class SentimentScorer:
    def __init__(self, model_dir: str, device_idx: int):
        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        mdl = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True
        )
        self.pipe = pipeline(
            "sentiment-analysis",
            model=mdl,
            tokenizer=tok,
            device=device_idx,
            batch_size=1,
            truncation=True
        )

    def score(self, text: str):
        r = self.pipe(text)[0]
        return LABEL_MAP.get(r["label"], r["label"]), round(r["score"], 4)

# ───────────────────── 2 · RELEVANCE DETECTION ─────────────────────
class RelevanceScorer:
    def __init__(self, model_dir: str, device: str = "cpu"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True)
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    def get_embedding(self, text: str) -> torch.Tensor:
        tokens = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(self.device)
        with torch.no_grad():
            outputs = self.model(**tokens)
            # Use [CLS] token (first token) representation or mean pooling
            cls_embedding = outputs.last_hidden_state[:, 0, :]  # [batch, hidden]
            # OR: mean pooling over valid tokens
            # cls_embedding = outputs.last_hidden_state.mean(dim=1)
        return cls_embedding

    def similarity(self, text1: str, text2: str) -> float:
        emb1 = self.get_embedding(text1)
        emb2 = self.get_embedding(text2)
        sim = F.cosine_similarity(emb1, emb2)
        return sim.item()

    def is_related(self, tweet: str, reply: str, threshold: float = 0.7) -> str:
        if not tweet.strip() or not reply.strip():
            return "Unrelated"
        sim = self.similarity(tweet, reply)
        return "Related" if sim >= threshold else "Unrelated"
    
# ───────────────────────── 3 · MAIN ────────────────────────────────
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device", default=(
            "cuda" if torch.cuda.is_available() else
            ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        )
    )
    args = parser.parse_args()

    device_idx = 0 if args.device.startswith("cuda") else -1
    print(f"Device: {args.device}")

    # Initialize scorers
    scorer = SentimentScorer(XLMR_SENT_DIR, device_idx)
    relevance_scorer = RelevanceScorer(model_dir=XLMR_SENT_DIR, device="cuda:0" if torch.cuda.is_available() else "cpu")

    # Read data
    tweets  = pd.read_csv(TWEETS_CSV,  encoding="utf-8-sig")
    replies = pd.read_csv(REPLIES_CSV, encoding="utf-8-sig")

    # Join replies to their tweets
    merged = replies.merge(
        tweets[["tweet_id", "tweet_text"]],
        on="tweet_id", how="left"
    )

    records = []
    total = len(merged)
    for idx, row in tqdm(merged.iterrows(), total=total, desc="Processing replies"):
        tweet_text = str(row["tweet_text"])
        reply_text = str(row["reply_text"])

        # Sentiment analysis on reply
        sent_label, sent_score = scorer.score(reply_text)
        # Relevance detection
        relevance = relevance_scorer.is_related(tweet_text, reply_text)

        # Print line-by-line
        print(f"\n--- Pair #{idx+1}/{total} ---")
        print(f"Tweet      : {tweet_text}")
        print(f"Reply      : {reply_text}")
        print(f"Sentiment  : {sent_label} ({sent_score:.2%})")
        print(f"Relevance  : {relevance}")

        # Collect for CSV
        records.append({
            "tweet_id":         row["tweet_id"],
            "tweet_text":       tweet_text,
            "reply_text":       reply_text,
            "reply_sentiment":  sent_label,
            "reply_confidence": sent_score,
            "reply_relevance":  relevance
        })

    # Save results
    out_df = pd.DataFrame(records)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n✅ {OUTPUT_CSV} written ({len(out_df)} rows)")

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()