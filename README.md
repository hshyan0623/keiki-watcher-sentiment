# Text-Based Economic Expectation Index from Japan's Economy Watchers Survey

Building a **text-only economic expectation index** for Japan by applying NLP to the
free-text comments of the Cabinet Office's Economy Watchers Survey (景気ウォッチャー調査)
— tokenization, supervised sentiment modeling, index aggregation, and a
policy-expectation slice.

[日本語版 README](README.ja.md) | [中文版 README](README.zh.md)

> **Note on data provenance.** My original research on this topic used a large-scale
> X (Twitter) corpus maintained by my supervisor's lab, which cannot be made public.
> This repository reproduces the same methodology end-to-end on a fully public,
> officially licensed data source, so that every result here can be replicated
> from scratch by anyone.

## Why this data

Every month the Cabinet Office interviews ~2,050 "economy watchers" (taxi drivers,
store managers, recruiters...) across 12 regions. Each record contains a 5-level
judgment (◎○□▲× → the official Diffusion Index) **and a free-text reason**. It is,
in effect, a labeled economic-sentiment corpus updated monthly since 2000 — ideal
for testing how much of the economic outlook can be recovered from text alone.
Two questions are asked: current conditions (現状) and the 2–3 month outlook
(先行き) — the latter is precisely an *expectation* measure.

## Pipeline

01_download.py       Scrape the survey index page, discover irregular monthly URLs,
download 判断理由集 CSVs (現状 + 先行き), 24 months
02_parse.py          Parse semi-structured, mixed-encoding government CSVs
(CP932 until late 2025, UTF-8 after; encoding is sniffed)
-> tidy panel: 61,146 comments x (month, region, category,
sector, judgment, text)
03_nlp_features.py   SudachiPy tokenization (SplitMode.C), content words only,
dictionary forms, domain stopwords
04_build_index.py    TF-IDF + logistic regression predicts the 5-level judgment
from text; probability-weighted scores aggregate into monthly
indices (national / 12 regions / policy slice)
05_visualize.py      Time-series figures with Japanese font handling

## Validation

Temporal split — the last 4 survey months are held out entirely:

| Metric | Value |
|---|---|
| Test accuracy (5-class) | **0.574** vs majority baseline 0.408 |
| Score MAE | 0.132 (one judgment step = 0.25) |
| Corr(official DI, text index), 現状 | **0.935** |
| Corr(official DI, text index), 先行き | **0.970** |

The text index is computed **without ever seeing the judgment labels** at inference
time: the model reads only the comment, outputs class probabilities, and the
probability-weighted score is averaged by month. A 0.97 correlation with the
official DI means the survey's quantitative signal is almost fully recoverable
from its qualitative text.

![national](outputs/figures/fig_national.png)

## Findings

**1. Expectations led the 2026 tariff shock.** From 2026-03 the 先行き index
collapsed from 52 to 38 — deeper than the 現状 index — as comments filled with
「米国の関税政策」「不透明」. By 2026-06/07 先行き rebounded first, on
post-election economic-package expectations. The classic pattern of expectations
moving before conditions is visible in a single chart.

**2. A preference reversal in the policy slice.** Comments mentioning policy
keywords (補助金, 減税, 賃上げ, 関税, 経済対策...; 7.5% of the corpus) were
systematically *more pessimistic* than average through 2025-09 — policy appearing
as a grievance ("support ended", "wages not keeping up"). From 2025-10 the slice
converges and twice crosses *above* the overall index (2025-11, 2026-03) — the
same keywords now carrying hope (new administration, tax-cut debate). Policy
sentiment flipped from complaint to expectation, and the slice's higher volatility
shows it carries information beyond the aggregate.

![policy](outputs/figures/fig_policy.png)

**3. Regional heterogeneity.** Okinawa is the only region spending most of the
sample above 50 (inbound-tourism driven, decoupled from the national
cost-of-living narrative) and was hit mildly by the tariff shock; manufacturing
regions (東海, 中国, 北陸) fell hardest.

![regions](outputs/figures/fig_regions.png)

## Limitations

- **Center shrinkage under vocabulary drift.** In the held-out 2026 downturn the
  text index underestimates the fall by 3–6 points, and the gap is largest in the
  hardest-hit regions (北陸: official 34 vs text 40). The shock was driven by
  vocabulary (tariff terms) that was rare in training; a linear TF-IDF model
  regresses toward the middle classes. Remedies: rolling retraining, or replacing
  TF-IDF with pretrained language-model embeddings.
- The 判断理由集 contains only the "principal and characteristic" responses
  selected by the survey office, not all ~2,050 raw answers.
- 24 months of coverage here; the survey goes back to 2000 (older files via the
  archive page) — extending the window is mechanical.

## Reproduce

```bash
pip install -r requirements.txt   # pandas, scikit-learn, sudachipy, sudachidict_core, matplotlib
python src/01_download.py         # ~1 min, polite 1s delay per request
python src/02_parse.py
python src/03_nlp_features.py
python src/04_build_index.py
python src/05_visualize.py
```

## Stack

Python: pandas, scikit-learn (TF-IDF, logistic regression), SudachiPy (Japanese
morphological analysis), matplotlib · Data engineering: web scraping with
irregular URL discovery, mixed-encoding parsing (CP932/UTF-8), semi-structured
government CSV -> tidy panel