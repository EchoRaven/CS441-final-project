"""
CS 441 Final Project - collect candidate real-world churn narratives.

Pulls PUBLIC posts from ISP / home-service subreddits via Reddit's public
search JSON endpoint (no login, polite User-Agent, rate-limited). These are
only CANDIDATES: you read each one and hand-code it into eval_coding_template.csv.
The ML problem and labels are defined BY YOU, which is exactly what the final
project requires (self-designed evaluation set, not a prepared ML dataset).

ISP / home-service sources are chosen on purpose so the posts actually mention
contract type, tenure, monthly price, DSL vs fiber, and tech support -- the
same feature schema as the training data.

If Reddit blocks the request (403/429), just browse those subreddits or sites
like Trustpilot / ConsumerAffairs by hand and paste URLs + notes into the
template. The source does not have to be Reddit; it has to be real and
self-curated.

Run:  python3 collect_candidates.py
Out:  out/candidates.csv
"""

import csv
import json
import time
import urllib.request
import urllib.parse
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

UA = "cs441-fp-collector/0.1 (coursework; contact via reddit)"

SUBREDDITS = [
    "Comcast_Xfinity", "CenturyLink", "Frontier", "ATT",
    "verizonfios", "HomeNetworking", "Spectrum",
]
QUERIES = ["cancel", "switching", "leaving", "staying with", "years with"]

MAX_PER_QUERY = 50
SLEEP = 2.0  # seconds between requests, be polite


def fetch(sub, query):
    q = urllib.parse.quote(query)
    url = (f"https://www.reddit.com/r/{sub}/search.json"
           f"?q={q}&restrict_sr=1&sort=relevance&t=all"
           f"&limit={MAX_PER_QUERY}&raw_json=1")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.load(resp)


def main():
    seen = set()
    rows = []
    for sub in SUBREDDITS:
        for query in QUERIES:
            try:
                data = fetch(sub, query)
            except Exception as e:
                print(f"[skip] r/{sub} q='{query}': {e}")
                time.sleep(SLEEP)
                continue
            children = data.get("data", {}).get("children", [])
            n = 0
            for c in children:
                d = c.get("data", {})
                perma = d.get("permalink", "")
                if not perma or perma in seen:
                    continue
                body = (d.get("selftext") or "").strip().replace("\n", " ")
                if len(body) < 40:  # skip near-empty link posts
                    continue
                seen.add(perma)
                rows.append({
                    "subreddit": sub,
                    "source_url": "https://www.reddit.com" + perma,
                    "title": (d.get("title") or "").strip(),
                    "text": body[:1200],
                    "score": d.get("score", 0),
                })
                n += 1
            print(f"r/{sub:16s} q='{query:12s}' -> {n} kept "
                  f"(total {len(rows)})")
            time.sleep(SLEEP)

    out_path = OUT / "candidates.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["subreddit", "source_url", "title", "text", "score"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} candidates -> {out_path}")
    if not rows:
        print("Got nothing (Reddit may be blocking). Collect by hand instead: "
              "browse the subreddits above or Trustpilot/ConsumerAffairs and "
              "paste URLs + notes straight into eval_coding_template.csv.")


if __name__ == "__main__":
    main()
