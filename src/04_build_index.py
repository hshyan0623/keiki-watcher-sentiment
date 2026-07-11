"""
Step 4: Build text-based economic expectation indices.

Pipeline:
  1. Validation: TF-IDF + logistic regression predicts the 5-level judgment
     (◎○□▲×) from comment text alone. Temporal split: last 4 survey months
     held out as test set (no time leakage).
  2. Index construction, monthly:
       index_official = mean(actual score) * 100        (official-style DI)
       index_text     = mean(prob-weighted pred score) * 100  (text-only)
     Scopes: national x kind(genjo/sakiyuki), region x kind,
             and a policy slice (comments mentioning policy keywords).
  3. Save indices + model diagnostics.

Input : data/processed/watcher_tokens.csv
Output: data/processed/indices_national.csv, indices_region.csv,
        indices_policy.csv, model_report.txt
Requires: scikit-learn
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error

IN_ = Path("data/processed/watcher_tokens.csv")
OUT_DIR = Path("data/processed")
N_TEST_MONTHS = 4
SCORE = {"◎": 1.0, "○": 0.75, "□": 0.5, "▲": 0.25, "×": 0.0}
POLICY_KW = ["補助金", "減税", "賃上げ", "関税", "物価対策", "給付",
             "政策", "定額減税", "経済対策", "最低賃金"]

def main():
    df = pd.read_csv(IN_)
    pub = pd.to_datetime(df["pub_date"], format="%Y%m%d")
    df["survey_month"] = (pub - pd.offsets.MonthBegin(1)).dt.to_period("M").astype(str)

    # ---- 1. validation with temporal split ----
    months = sorted(df["survey_month"].unique())
    test_months = months[-N_TEST_MONTHS:]
    is_test = df["survey_month"].isin(test_months)
    print(f"Months: {months[0]} .. {months[-1]} ({len(months)}) | test = {test_months}")

    vec = TfidfVectorizer(max_features=30000, min_df=3, ngram_range=(1, 2))
    X_tr = vec.fit_transform(df.loc[~is_test, "tokens"])
    X_te = vec.transform(df.loc[is_test, "tokens"])
    y_tr, y_te = df.loc[~is_test, "judgment"], df.loc[is_test, "judgment"]

    clf = LogisticRegression(max_iter=3000, C=2.0)
    clf.fit(X_tr, y_tr)

    w = np.array([SCORE[c] for c in clf.classes_])
    pred_te = clf.predict(X_te)
    prob_te = clf.predict_proba(X_te) @ w
    acc = accuracy_score(y_te, pred_te)
    base = y_te.value_counts(normalize=True).max()
    mae = mean_absolute_error(y_te.map(SCORE), prob_te)
    report = (f"Test accuracy : {acc:.3f}  (majority baseline {base:.3f})\n"
              f"Score MAE     : {mae:.4f}  (one judgment step = 0.25)\n"
              f"Train/test    : {(~is_test).sum()} / {is_test.sum()} comments\n")
    print(report)
    (OUT_DIR / "model_report.txt").write_text(report, encoding="utf-8")

    # ---- 2. score every comment with the model (prob-weighted) ----
    X_all = vec.transform(df["tokens"])
    df["pred_score"] = clf.predict_proba(X_all) @ w

    def build(g):
        return pd.Series({"index_official": g["score"].mean() * 100,
                          "index_text": g["pred_score"].mean() * 100,
                          "n": len(g)})

    nat = df.groupby(["survey_month", "kind"]).apply(build, include_groups=False).reset_index()
    reg = df.groupby(["survey_month", "kind", "region"]).apply(build, include_groups=False).reset_index()

    pol_mask = df["text"].str.contains("|".join(POLICY_KW), na=False)
    pol = (df[pol_mask].groupby(["survey_month", "kind"])
           .apply(build, include_groups=False).reset_index())
    print(f"Policy slice: {pol_mask.sum()} comments ({pol_mask.mean():.1%} of all)")

    nat.to_csv(OUT_DIR / "indices_national.csv", index=False)
    reg.to_csv(OUT_DIR / "indices_region.csv", index=False)
    pol.to_csv(OUT_DIR / "indices_policy.csv", index=False)

    corr = nat.pivot(index="survey_month", columns="kind",
                     values=["index_official", "index_text"])
    print("\nNational monthly indices (first/last 3):")
    print(pd.concat([corr.head(3), corr.tail(3)]).round(1))
    r = nat.groupby("kind").apply(
        lambda g: g["index_official"].corr(g["index_text"]), include_groups=False)
    print("\nCorr(official, text) by kind:\n", r.round(3))
    print(f"\nSaved -> {OUT_DIR}/indices_national.csv, indices_region.csv, indices_policy.csv")

if __name__ == "__main__":
    main()