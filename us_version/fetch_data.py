"""Download a curated corpus of landmark US case law (public domain / CC0).

Source: harvard-lil/cold-cases (CourtListener bulk data, CC0) via the Hugging Face
datasets-server filter API, so we pull only the rows we need instead of 30+ GB.

Default corpus:
  * US Supreme Court opinions cited >= 100 times (landmark cases)
  * Federal appellate opinions cited >= 150 times
Usage:  python fetch_data.py [--scotus-min 100] [--federal-min 150] [--max 900]
"""
import argparse
import json
import time

import requests

from config import RAW_CASES

API = "https://datasets-server.huggingface.co/filter"
DATASET = "harvard-lil/cold-cases"
PAGE = 100
KEEP = ["id", "slug", "case_name", "case_name_short", "date_filed", "citations", "citation_count",
        "court_short_name", "court_full_name", "judges", "syllabus", "summary",
        "disposition", "posture", "headnotes", "opinions"]


def fetch_page(where, offset, retries=8):
    params = {"dataset": DATASET, "config": "default", "split": "train", "where": where,
              "orderby": '"citation_count" DESC', "offset": offset, "length": PAGE}
    for attempt in range(retries):
        try:
            r = requests.get(API, params=params, timeout=120)
            d = r.json()
            if "rows" in d:
                return d
            print(f"  server busy ({d.get('error', r.status_code)}), retrying...")
        except Exception as e:  # network hiccup
            print(f"  error {e}, retrying...")
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch offset={offset} for {where}")


def fetch(where, limit):
    rows, offset, total = [], 0, None
    while total is None or (offset < total and len(rows) < limit):
        d = fetch_page(where, offset)
        total = d["num_rows_total"]
        rows += [r["row"] for r in d["rows"]]
        offset += PAGE
        print(f"  {len(rows)}/{min(total, limit)}")
    return rows[:limit]


def usable(row):
    ops = [o for o in (row.get("opinions") or []) if (o.get("opinion_text") or "").strip()]
    return sum(len(o["opinion_text"]) for o in ops) > 2000  # skip one-line orders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scotus-min", type=int, default=100)
    ap.add_argument("--federal-min", type=int, default=150)
    ap.add_argument("--max", type=int, default=900, help="max cases per query")
    a = ap.parse_args()

    queries = [
        ("US Supreme Court", f"\"court_short_name\"='Supreme Court' AND \"citation_count\">={a.scotus_min}"),
        ("Federal appellate", f"\"court_type\"='F' AND \"court_short_name\"<>'Supreme Court' "
                              f"AND \"citation_count\">={a.federal_min}"),
    ]
    seen, out = set(), []
    for label, where in queries:
        print(f"Fetching {label} ...")
        for row in fetch(where, a.max):
            # de-duplicate the same decision imported from two reporters
            key = ((row.get("case_name") or "").lower(), row.get("date_filed"))
            if key in seen or not usable(row):
                continue
            seen.add(key)
            out.append({k: row.get(k) for k in KEEP})

    RAW_CASES.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW_CASES, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(out)} cases -> {RAW_CASES}")


if __name__ == "__main__":
    main()
