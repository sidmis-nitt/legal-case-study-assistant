"""Command-line search.

  python search.py "What standard of review applies to a trial court's exclusion of expert testimony?"
  python search.py --threshold 0.7 --json "qualified immunity clearly established law"
  python search.py            (interactive mode)
"""
import argparse
import json
import sys
import textwrap

import config as C
from rag import LegalRAG

W = 100


def show(out):
    print("=" * W)
    print(f"Q: {out['query']}")
    if out["focus_cases"]:
        print(f"Case detected in question: {'; '.join(out['focus_cases'])}")
    res = out["results"]
    print(f"{len(res)} passage(s) cleared the relevance threshold of {out['threshold']:.2f}")
    print("=" * W)
    for n, r in enumerate(res, 1):
        print(f"\n[{n}] {r['case_name']}, {r['citation']} ({r['court']}, {r['date'][:4]})")
        print(f"    {r['voice']}{' - ' + r['author'] if r['author'] else ''}   |   relevance {r['score']:.3f}"
              f"   |   cited by {r['cited_by']} later opinions")
        for s in r["key_passages"]:
            print(textwrap.fill(">> " + s, W, initial_indent="    ", subsequent_indent="       "))
        for k, v in r["key_sentences"].items():
            print(textwrap.fill(f"{k}: {v[0]}", W, initial_indent="    * ", subsequent_indent="      "))
        if r["statutes"]:
            print(f"    Statutes/provisions: {'; '.join(r['statutes'])}")
        if r["cases_cited"]:
            print(f"    Authorities cited: {'; '.join(r['cases_cited'][:5])}")
        print(textwrap.fill(r["text"][:700] + (" ..." if len(r["text"]) > 700 else ""), W,
                            initial_indent="    | ", subsequent_indent="    | "))
    if not res:
        print("\nNo passage met the threshold. Try rephrasing, naming the case, or lowering --threshold.")
    if out["near_misses"]:
        print("\nBelow-threshold candidates (for reference only):")
        for r in out["near_misses"]:
            print(f"  - {r['score']:.3f}  {r['case_name']} ({r['voice']})")
    d = out["digest"]
    if res:
        print("\n" + "-" * W + "\nKEY DETAILS ACROSS RESULTS")
        for case, h in d["holdings"]:
            print(textwrap.fill(f"Holding [{case}]: {h}", W, initial_indent="  - ", subsequent_indent="    "))
        if d["statutes"]:
            print(f"  - Provisions: {'; '.join(d['statutes'])}")
        if d["authorities"]:
            print(f"  - Frequently cited authorities: {'; '.join(d['authorities'][:6])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="*")
    ap.add_argument("--threshold", type=float, default=C.THRESHOLD)
    ap.add_argument("-k", type=int, default=C.TOP_K)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rag = LegalRAG()
    queries = [" ".join(a.query)] if a.query else None
    while True:
        q = queries.pop() if queries else input("\nLegal question (blank to quit): ").strip()
        if not q:
            break
        out = rag.search(q, top_k=a.k, threshold=a.threshold)
        print(json.dumps(out, indent=2, ensure_ascii=False)) if a.json else show(out)
        if a.query:
            break


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
