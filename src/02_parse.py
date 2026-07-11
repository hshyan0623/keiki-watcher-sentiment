"""
Step 2: Parse 景気ウォッチャー調査 判断理由集 CSVs into a tidy panel.

Input : data/raw/pub_YYYYMMDD_watcher{4,5}.csv  (semi-structured)
Output: data/processed/watcher_panel.csv  with columns:
        pub_date, kind(genjo/sakiyuki), region, subregion, category,
        judgment, score, sector, reason_tag(genjo only), text

Structure of the raw files:
  - Section header rows:  １．北海道（地域別調査機関：...）  -> sets current region
  - Block start rows: quoted multi-line cell "家計\n動向\n関連\n\n(北海道)" -> category
  - Data rows: [分野, subregion, 判断(◎○□▲×), 業種・職種, (判断の理由,) 説明]
  - Placeholder rows with 業種 == '－' are skipped.
Encoding: the Cabinet Office unified CSV encoding to UTF-8 in late 2025
  (announced 2025-12-08); earlier files are CP932. We sniff both.
DI convention: ◎=1.0, ○=0.75, □=0.5, ▲=0.25, ×=0.0
"""
import csv
import io
import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
OUT = Path("data/processed/watcher_panel.csv")

SCORE = {"◎": 1.0, "○": 0.75, "□": 0.5, "▲": 0.25, "×": 0.0}
REGION_RE = re.compile(r"[０-９0-9]+．(\S+?)（")
CATEGORY_RE = re.compile(r"(家計|企業|雇用)")

def read_text(path: Path) -> str:
    """Government CSVs switched from CP932 to UTF-8 in late 2025; sniff both."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp932"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path.name} as UTF-8 or CP932")

def parse_file(path: Path) -> list[dict]:
    kind = "genjo" if "watcher4" in path.name else "sakiyuki"
    pub_date = re.search(r"pub_(\d{8})_", path.name).group(1)
    rows_out = []
    region, category = None, None

    text_all = read_text(path)
    for row in csv.reader(io.StringIO(text_all)):
        if not row or all(not c.strip() for c in row):
            continue
        first = row[0].strip()

        # region section header, e.g. 　１．北海道（地域別調査機関：...）
        m = REGION_RE.search(first)
        if m and len([c for c in row if c.strip()]) <= 2:
            region = m.group(1)
            continue

        # block start: 分野 cell like 家計\n動向\n関連\n\n(北海道)
        if first and CATEGORY_RE.search(first):
            cm = CATEGORY_RE.search(first)
            category = {"家計": "household", "企業": "corporate",
                        "雇用": "employment"}[cm.group(1)]
            # fall through: this row may also carry the first data record

        # data row: judgment symbol in 3rd column
        if len(row) >= 5 and row[2].strip() in SCORE:
            judgment = row[2].strip()
            sector = row[3].strip()
            if sector in ("－", "＊", ""):
                continue                     # placeholder rows
            if kind == "genjo":
                reason_tag = row[4].strip() if len(row) > 4 else ""
                text = row[5].strip() if len(row) > 5 else ""
            else:
                reason_tag = ""
                text = row[4].strip() if len(row) > 4 else ""
            text = text.lstrip("・").strip()
            if not text or text in ("－", "＊"):
                continue
            rows_out.append({
                "pub_date": pub_date, "kind": kind,
                "region": region, "subregion": row[1].strip(),
                "category": category, "judgment": judgment,
                "score": SCORE[judgment], "sector": sector,
                "reason_tag": reason_tag, "text": text,
            })
    return rows_out

def main():
    files = sorted(RAW_DIR.glob("pub_*_watcher*.csv"))
    if not files:
        raise SystemExit(f"No raw files found in {RAW_DIR}/")
    all_rows = []
    for p in files:
        recs = parse_file(p)
        print(f"{p.name}: {len(recs)} records")
        all_rows.extend(recs)
    df = pd.DataFrame(all_rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(df)} rows -> {OUT}")
    print("\nRegions:", df["region"].nunique(), "| sample:", sorted(df["region"].unique())[:6])
    print("Judgment distribution:\n", df["judgment"].value_counts())
    print("Category distribution:\n", df["category"].value_counts())

if __name__ == "__main__":
    main()