"""
Step 3: Japanese NLP features — tokenize watcher comments with SudachiPy.

Input : data/processed/watcher_panel.csv
Output: data/processed/watcher_tokens.csv  (adds a `tokens` column:
        space-joined dictionary forms of content words)

Design choices:
  - SudachiPy SplitMode.C (longest units: 物価上昇 stays one token)
  - Keep content words only: 名詞 / 動詞 / 形容詞
  - Normalize to dictionary form (増えて -> 増える)
  - Drop single-char surfaces and a small domain stopword list
    (auxiliary verbs like する/いる carry no sentiment;
     客/店/月 appear in almost every comment -> no discriminative power)
Requires: pip install sudachipy sudachidict_core
"""
from pathlib import Path

import pandas as pd
from sudachipy import dictionary, tokenizer as tk

IN_  = Path("data/processed/watcher_panel.csv")
OUT  = Path("data/processed/watcher_tokens.csv")

TOK = dictionary.Dictionary().create()
MODE = tk.Tokenizer.SplitMode.C
KEEP = {"名詞", "動詞", "形容詞"}
STOP = {"する", "いる", "ある", "なる", "おる", "こと", "もの", "ため", "よう",
        "みる", "いう", "できる", "月", "年", "前年", "客", "店"}

def tokenize(text: str) -> str:
    toks = [m.dictionary_form() for m in TOK.tokenize(str(text)[:500], MODE)
            if m.part_of_speech()[0] in KEEP
            and len(m.surface()) > 1
            and m.dictionary_form() not in STOP]
    return " ".join(toks)

def main():
    df = pd.read_csv(IN_)
    print(f"Tokenizing {len(df)} comments ...")
    df["tokens"] = df["text"].map(tokenize)
    n_empty = (df["tokens"].str.len() == 0).sum()
    df = df[df["tokens"].str.len() > 0].reset_index(drop=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df)} rows -> {OUT}  (dropped {n_empty} empty-token rows)")
    print("\nSample:")
    print(df[["judgment", "tokens"]].head(3).to_string(index=False, max_colwidth=60))

if __name__ == "__main__":
    main()