#!/usr/bin/env python3
"""
analysis_subcategory.py  •  OFF-LINE PIPELINE with manual zero-shot NLI scoring

1. Reads `tweet.csv` and `replies.csv`
2. Joins replies to their tweets by tweet_id
3. Coarse sentiment via local XLM-RoBERTa sentiment model (`./xlmr.sentiment`)
4. Fine-grained subclassification by manually scoring each candidate label
   with the entailment head of a local NLI model (`./xlmr.xnli`)
5. Semantic relevance via mean-pooled XLM-R embeddings
6. Prints each pair with sentiment/subclass/relevance
7. Saves `tweet_reply_sentiment.csv`
"""

import warnings
from typing import Tuple, List
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModel,
    pipeline
)

warnings.filterwarnings("ignore")

# ───────────────── CONFIG ─────────────────
XLMR_SENT_DIR = "./xlmr.sentiment"
XLMR_NLI_DIR  = "./xlmr.xnli"
TWEETS_CSV    = "combined_tweets_utf8.csv"
REPLIES_CSV   = "combined_replies_utf8.csv"
OUTPUT_CSV    = "tweet_reply_sentiment.csv"

# ─────────── Coarse Sentiment Scorer ───────────
COARSE_LABELS = {"LABEL_0":"Negative","LABEL_1":"Neutral","LABEL_2":"Positive"}

class SentimentScorer:
    def __init__(self, model_dir: str, device_idx: int):
        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        mdl = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
        self.pipe = pipeline("sentiment-analysis", model=mdl, tokenizer=tok,
                             device=device_idx, batch_size=1, truncation=True)
    def score(self, text: str) -> Tuple[str,float]:
        out = self.pipe(text)[0]
        lbl = COARSE_LABELS.get(out["label"], out["label"])
        return lbl, round(out["score"],4)

# ─────────── Manual Zero-Shot Subclassifier ───────────
class SubcategoryClassifier:
    def __init__(self, model_dir: str, device: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model     = AutoModelForSequenceClassification.from_pretrained(
                             model_dir, local_files_only=True
                         ).to(device)
        cfg = self.model.config
        # find the entailment label id
        self.entail_id = cfg.label2id.get("entailment", None)
        if self.entail_id is None:
            raise ValueError("No 'entailment' in label2id of NLI model config")

    @torch.inference_mode()
    def classify(self, text: str, coarse: str) -> str:
        if coarse == "Neutral":
            return "neutral"
        if coarse.lower() == "negative":
            candidates = ["hate", "criticism", "insult"]
        elif coarse.lower() == "positive":
            candidates = ["support", "praise", "celebration"]
        else:  # Neutral
            candidates = ["hate", "criticism", "insult","support", "praise", "celebration"]
            
        best_label, best_score = "neutral", -1.0
        for lbl in candidates:
            # encode premise-hypothesis pair
            enc = self.tokenizer(text, f"This example is {lbl}.",
                                 return_tensors="pt", truncation=True, padding=True)
            enc = {k:v.to(self.model.device) for k,v in enc.items()}
            logits = self.model(**enc).logits[0]                       # [num_labels]
            probs  = F.softmax(logits, dim=-1)                        # softmax over {contradiction, neutral, entailment}
            score  = probs[self.entail_id].item()                     # entailment prob
            if score > best_score:
                best_score, best_label = score, lbl
        return best_label

# ─────────── Semantic Relevance Scorer ───────────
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

    def is_related(self, tweet: str, reply: str, threshold: float = 0.6) -> str:
        if not tweet.strip() or not reply.strip():
            return "Unrelated"
        sim = self.similarity(tweet, reply)
        return "Related" if sim >= threshold else "Unrelated", sim
   
# ───────────────── MAIN ─────────────────
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=(
        "cuda" if torch.cuda.is_available()
        else ("mps" if getattr(torch.backends,"mps",None) and torch.backends.mps.is_available()
              else "cpu")
    ))
    args = parser.parse_args()
    device, dev_idx = args.device, (0 if args.device.startswith("cuda") else -1)
    print(f"Device: {device}")

    scorer    = SentimentScorer(XLMR_SENT_DIR, dev_idx)
    subclf    = SubcategoryClassifier(XLMR_NLI_DIR, device)
    relevance = RelevanceScorer(XLMR_SENT_DIR, device)

    tweets = pd.read_csv(TWEETS_CSV, encoding="utf-8-sig", dtype={"tweet_id": str})
    replies = pd.read_csv(REPLIES_CSV, encoding="utf-8-sig", dtype={"tweet_id": str})
    # Strip any accidental spaces
    tweets["tweet_id"] = tweets["tweet_id"].str.strip()
    replies["tweet_id"] = replies["tweet_id"].str.strip()
    merged = replies.merge(tweets[["tweet_id", "tweet_text", "tweet_date"]], on="tweet_id", how="left")
    
    # Process each reply-tweet pair
    records: List[dict] = []
    for i, row in tqdm(merged.iterrows(), total=len(merged), desc="Processing"):
        t_text = str(row.get("tweet_text", ""))
        r_text = str(row.get("reply_text", ""))

        coarse_lbl, coarse_score = scorer.score(r_text)
        fine_lbl = subclf.classify(r_text, coarse_lbl)
        rel_lbl, rel_score = relevance.is_related(t_text, r_text)

        print(f"\n--- Pair #{i+1}/{len(merged)} ---")
        print(f"Tweet     : {t_text}")
        print(f"Reply     : {r_text}")
        print(f"Sentiment : {coarse_lbl} ({coarse_score:.2%}) → {fine_lbl}")
        print(f"Relevance : {rel_lbl} (sim={rel_score:.2f})")

        records.append({
            "tweet_id":          row["tweet_id"],
            "tweet_text":        t_text,
            "tweet_date":        row.get("tweet_date", ""),
            "reply_username":    row.get("reply_username", ""),
            "reply_text":        r_text,
            "reply_date":        row.get("reply_date", ""),
            "reply_sentiment":   coarse_lbl,
            "reply_confidence":  coarse_score,
            "reply_subcategory": fine_lbl,
            "reply_relevance":   rel_lbl,
            "relevance_score":   round(rel_score,4)
        })

    pd.DataFrame(records).to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n✅ {OUTPUT_CSV} written ({len(records)} rows)")

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()