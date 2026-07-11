"""
Step 5: Visualize the expectation indices.

Input : data/processed/indices_{national,region,policy}.csv
Output: outputs/figures/fig_national.png, fig_policy.png, fig_regions.png

Note on fonts: matplotlib's default font renders Japanese as tofu (□).
We pick the first available Japanese font (Yu Gothic on Windows).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

IN_DIR = Path("data/processed")
OUT_DIR = Path("outputs/figures")

def set_jp_font():
    candidates = ["Yu Gothic", "Meiryo", "MS Gothic", "Hiragino Sans",
                  "Noto Sans CJK JP", "IPAexGothic"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for c in candidates:
        if c in available:
            plt.rcParams["font.family"] = c
            return c
    return None  # fall back silently; labels are mostly ASCII anyway

def load(name):
    df = pd.read_csv(IN_DIR / f"indices_{name}.csv")
    df["month"] = pd.to_datetime(df["survey_month"])
    return df

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    font = set_jp_font()
    print("JP font:", font)

    nat, reg, pol = load("national"), load("region"), load("policy")

    # ---- Fig 1: national, official vs text, genjo vs sakiyuki ----
    fig, ax = plt.subplots(figsize=(11, 5.5))
    styles = {("genjo", "index_official"):  ("#1f4e79", "-",  "現状 official DI"),
              ("genjo", "index_text"):      ("#1f4e79", "--", "現状 text index"),
              ("sakiyuki", "index_official"): ("#c0504d", "-",  "先行き official DI"),
              ("sakiyuki", "index_text"):     ("#c0504d", "--", "先行き text index")}
    for (kind, col), (c, ls, label) in styles.items():
        g = nat[nat["kind"] == kind].sort_values("month")
        ax.plot(g["month"], g[col], color=c, linestyle=ls, label=label, lw=1.8)
    ax.axhline(50, color="gray", lw=0.8, alpha=0.6)
    ax.set_title("景気ウォッチャー調査: official DI vs text-only index (national)")
    ax.set_ylabel("index (50 = neutral)")
    ax.legend(ncols=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_national.png", dpi=150)

    # ---- Fig 2: policy-slice expectation vs overall (sakiyuki, text) ----
    fig, ax = plt.subplots(figsize=(11, 5))
    g_all = nat[nat["kind"] == "sakiyuki"].sort_values("month")
    g_pol = pol[pol["kind"] == "sakiyuki"].sort_values("month")
    ax.plot(g_all["month"], g_all["index_text"], color="#555555",
            label="全体 (all comments)", lw=1.8)
    ax.plot(g_pol["month"], g_pol["index_text"], color="#2e7d32",
            label="政策言及コメント (policy-mentioning)", lw=1.8)
    ax.axhline(50, color="gray", lw=0.8, alpha=0.6)
    ax.set_title("Policy-expectation slice vs overall (先行き, text index)")
    ax.set_ylabel("index (50 = neutral)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_policy.png", dpi=150)

    # ---- Fig 3: 12-region small multiples (sakiyuki, official) ----
    regions = sorted(reg["region"].dropna().unique())
    fig, axes = plt.subplots(3, 4, figsize=(14, 8), sharex=True, sharey=True)
    for ax, r in zip(axes.flat, regions):
        g = reg[(reg["region"] == r) & (reg["kind"] == "sakiyuki")].sort_values("month")
        ax.plot(g["month"], g["index_official"], color="#1f4e79", lw=1.4)
        ax.plot(g["month"], g["index_text"], color="#c0504d", lw=1.2, ls="--")
        ax.axhline(50, color="gray", lw=0.6, alpha=0.6)
        ax.set_title(r, fontsize=10)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    fig.suptitle("先行き index by region (blue=official, red=text)", y=0.995)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_regions.png", dpi=150)

    print(f"Saved 3 figures -> {OUT_DIR}/")

if __name__ == "__main__":
    main()