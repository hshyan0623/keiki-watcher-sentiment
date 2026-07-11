"""
Step 1: Download 景気ウォッチャー調査 判断理由集 CSVs from Cabinet Office.

Strategy:
  1. Fetch the index page (統計表一覧) and discover monthly menu URLs
     of the form  https://www5.cao.go.jp/keizai3/YYYY/MMDDwatcher/menu.html
     (MMDD is the *publication* date and is irregular -> must be discovered).
  2. For each month, download:
       watcher4.csv  = 景気判断理由集（現状）
       watcher5.csv  = 景気判断理由集（先行き）
     Files are saved as raw bytes; encoding is handled later in 02_parse.py
     (older files may be Shift-JIS; encoding was unified only from 2024).
  3. Be polite to the government server: 1s delay, skip on failure.

Output: data/raw/pub_YYYYMMDD_watcher{4,5}.csv
Run   : python src/01_download.py
"""
import re
import time
import urllib.request
from pathlib import Path

INDEX_URL = "https://www5.cao.go.jp/keizai3/watcher_index.html"
BASE = "https://www5.cao.go.jp"
OUT_DIR = Path("data/raw")
N_MONTHS = 24          # how many most-recent months to download
DELAY_SEC = 1.0
UA = {"User-Agent": "Mozilla/5.0 (portfolio research; contact: github.com/hshyan0623)"}

def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()

def discover_menu_urls() -> list[str]:
    """Find monthly menu URLs from the index page, newest first."""
    html = fetch(INDEX_URL).decode("utf-8", errors="replace")
    # href may be absolute or relative; match the core pattern only
    pattern = re.compile(r"(\d{4})/(\d{4})watcher/menu\.html")
    seen, urls = set(), []
    for m in pattern.finditer(html):
        yyyy, mmdd = m.group(1), m.group(2)
        if (yyyy, mmdd) not in seen:
            seen.add((yyyy, mmdd))
            urls.append((int(yyyy + mmdd),
                         f"{BASE}/keizai3/{yyyy}/{mmdd}watcher/menu.html"))
    urls.sort(reverse=True)
    return [u for _, u in urls]

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    menus = discover_menu_urls()
    print(f"Discovered {len(menus)} monthly pages; downloading newest {N_MONTHS}.")

    n_ok, n_skip = 0, 0
    for menu_url in menus[:N_MONTHS]:
        m = re.search(r"/(\d{4})/(\d{4})watcher/", menu_url)
        yyyy, mmdd = m.group(1), m.group(2)
        for num, label in [(4, "genjo"), (5, "sakiyuki")]:
            csv_url = menu_url.replace("menu.html", f"watcher{num}.csv")
            dest = OUT_DIR / f"pub_{yyyy}{mmdd}_watcher{num}.csv"
            if dest.exists():
                print(f"  skip (exists): {dest.name}")
                continue
            try:
                data = fetch(csv_url)
                dest.write_bytes(data)
                print(f"  ok  : {dest.name}  ({len(data)//1024} KB, {label})")
                n_ok += 1
            except Exception as e:
                print(f"  FAIL: {csv_url}  ({e})")
                n_skip += 1
            time.sleep(DELAY_SEC)

    print(f"\nDone. downloaded={n_ok}, failed={n_skip}, dir={OUT_DIR.resolve()}")

if __name__ == "__main__":
    main()