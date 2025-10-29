#!/usr/bin/env python3
"""
analysis.py  •  OFF-LINE PIPELINE: tweet ↔ replies pairing with translation + sentiment & relevance

1. Reads `all_combined_tweets_utf8.csv` and `all_combined_replies_utf8.csv`
2. Joins replies to their tweets by tweet_id
3. Translates each tweet once and each reply once via IndicTrans2
4. Runs sentiment analysis on each reply (Positive/Neutral/Negative)
5. Detects relevance (Related/Unrelated) via token-overlap
6. Prints each tweet+reply pair with translations, sentiment, and relevance
7. Saves `tweet_reply_sentiment.csv`
"""

import re
import warnings
import pandas as pd
import torch
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    pipeline,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────── 0 · CONFIG ───────────────────────────────────────
INDICTRANS_DIR = "./indictrans2-indic-en-1B"  # local HF IndicTrans2 model
XLMR_SENT_DIR  = "./xlmr.sentiment"           # local HF sentiment model
TWEETS_CSV     = "all_combined_tweets_utf8.csv"
REPLIES_CSV    = "all_combined_replies_utf8.csv"
OUTPUT_CSV     = "tweet_reply_sentiment_translated.csv"

# ────────────────────────────────── 1 · LANGUAGE DETECTION ─────────────────────────────────
SCRIPT_PATTERNS = [
    (r"[\u0900-\u097F]", "hin_Deva"),
    (r"[\u0980-\u09FF]", "ben_Beng"),
    (r"[\u0A80-\u0AFF]", "guj_Gujr"),
    (r"[\u0A00-\u0A7F]", "pan_Guru"),
    (r"[\u0B00-\u0B7F]", "ory_Orya"),
    (r"[\u0B80-\u0BFF]", "tam_Taml"),
    (r"[\u0C00-\u0C7F]", "tel_Telu"),
    (r"[\u0C80-\u0CFF]", "kan_Knda"),
    (r"[\u0D00-\u0D7F]", "mal_Mlym"),
    (r"[\u0600-\u06FF]", "urd_Arab"),
]
def guess_lang(text: str) -> str:
    for pat, tag in SCRIPT_PATTERNS:
        if re.search(pat, text):
            return tag
    return "eng_Latn"

# ───────────────────────────────────── 2 · TRANSLATOR ─────────────────────────────────────
class IndicTranslator:
    TGT_LANG = "eng_Latn"
    def __init__(self, model_dir: str, device: str):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, trust_remote_code=True, local_files_only=True
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_dir, trust_remote_code=True, local_files_only=True
        ).to(self.device)
        from IndicTransToolkit.IndicTransToolkit.processor import IndicProcessor
        self.processor = IndicProcessor(inference=True)

    @torch.inference_mode()
    def translate(self, text: str, src_lang: str) -> str:
        batch = self.processor.preprocess_batch(
            [text], src_lang=src_lang, tgt_lang=self.TGT_LANG
        )
        enc = self.tokenizer(
            batch, padding=True, truncation=True, return_tensors="pt"
        ).to(self.device)
        out = self.model.generate(**enc, max_length=256, num_beams=5)
        dec = self.tokenizer.batch_decode(
            out, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )[0]
        return self.processor.postprocess_batch([dec], lang=self.TGT_LANG)[0]

# ───────────────────────────────────── 3 · SENTIMENT ──────────────────────────────────────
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

# ───────────────────────────────── 4 · RELEVANCE ───────────────────────────────────
def clean_tokens(text: str) -> set:
    text = re.sub(r"[^\w\s]", "", text.lower())
    return set(text.split())

def detect_relevance(tweet: str, reply: str, threshold: float = 0.2) -> str:
    tks = clean_tokens(tweet)
    rks = clean_tokens(reply)
    if not tks or not rks:
        return "Unrelated"
    overlap = tks & rks
    return "Related" if len(overlap) / max(len(tks), 1) >= threshold else "Unrelated"

# ─────────────────────────────────── 5 · MAIN ────────────────────────────────────────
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

    translator = IndicTranslator(INDICTRANS_DIR, args.device)
    scorer     = SentimentScorer(XLMR_SENT_DIR, device_idx)

    tweets  = pd.read_csv(TWEETS_CSV, encoding="utf-8-sig")
    replies = pd.read_csv(REPLIES_CSV, encoding="utf-8-sig")

    merged = replies.merge(
        tweets[["tweet_id", "tweet_text"]],
        on="tweet_id", how="left"
    )

    records = []
    total = len(merged)
    for idx, row in tqdm(merged.iterrows(), total=total, desc="Processing pairs"):
        orig_tweet = str(row["tweet_text"])
        orig_reply = str(row["reply_text"])
        lt = guess_lang(orig_tweet)
        lr = guess_lang(orig_reply)
        t_trans = translator.translate(orig_tweet, lt)
        r_trans = translator.translate(orig_reply, lr)
        sent_label, sent_score = scorer.score(r_trans)
        relevance = detect_relevance(t_trans, r_trans)
        print(f"\n--- Pair #{idx+1}/{total} ---")
        print(f"Tweet      : {orig_tweet}")
        print(f"↳ Translated: {t_trans}")
        print(f"Reply      : {orig_reply}")
        print(f"↳ Translated: {r_trans}")
        print(f"Sentiment  : {sent_label} ({sent_score:.2%})")
        print(f"Relevance  : {relevance}")
        records.append({
            "tweet_id":           row["tweet_id"],
            "tweet_text":         orig_tweet,
            "tweet_translation":  t_trans,
            "reply_text":         orig_reply,
            "reply_translation":  r_trans,
            "reply_sentiment":    sent_label,
            "reply_confidence":   sent_score,
            "reply_relevance":    relevance
        })

    out_df = pd.DataFrame(records)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n✅ {OUTPUT_CSV} written ({len(out_df)} rows)")

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()