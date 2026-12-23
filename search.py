"""Command-line search.

  python search.py "What is the punishment for murder?"
  python search.py "Someone stole my phone. What can they be punished with?"
  python search.py --threshold 0.7 --json "essential ingredients of cheating under Section 420"
  python search.py            (interactive mode)
"""
import argparse
import json
import sys
import textwrap

import config as C
from rag import LegalRAG

W = 100


def card(n, r):
    print(textwrap.fill(f"[{n}] {r['source']}", W, subsequent_indent="    "))
    print(f"    relevance {r['score']:.3f}" + (f"   |   {r['note']}" if r["note"] else ""))
    for s in r["key_passages"]:
        print(textwrap.fill(">> " + s, W, initial_indent="    ", subsequent_indent="       "))
    for k, v in r["key_sentences"].items():
        print(textwrap.fill(f"{k}: {v[0]}", W, initial_indent="    * ", subsequent_indent="      "))
    if r["sections"]:
        print(textwrap.fill(f"Sections: {'; '.join(r['sections'])}", W, initial_indent="    ", subsequent_indent="      "))
    if r["cases_cited"]:
        print(textwrap.fill(f"Cases cited: {'; '.join(r['cases_cited'][:5])}", W, initial_indent="    ",
                            subsequent_indent="      "))
    print(textwrap.fill(r["text"][:700] + (" ..." if len(r["text"]) > 700 else ""), W,
                        initial_indent="    | ", subsequent_indent="    | "))
    print()


def show(out):
    print("=" * W)
    print(f"Q: {out['query']}")
    if out["focus"]:
        print(f"Named in the question: {'; '.join(out['focus'])}")
    res = out["results"]
    if out["added_terms"]:
        print(f"Also searched for the legal terms: {'; '.join(out['added_terms'])}")
    print(f"{len(res)} passage(s) cleared the relevance threshold of {out['threshold']:.2f}")
    print("=" * W)
    for n, r in enumerate(res, 1):
        card(n, r)
    if out["closest"]:
        print("-" * W + f"\nCLOSEST AVAILABLE PASSAGES: below the {out['threshold']:.2f} threshold, so they may only "
              "partly answer the question\n" + "-" * W)
        for n, r in enumerate(out["closest"], len(res) + 1):
            card(n, r)
    if not res and not out["closest"]:
        print("\nNothing in the Indian Penal Code or the judgments here matches this question. "
              "Try describing what happened in a few plain words, or name the offence or section.")
    d = out["digest"]
    if res:
        print("-" * W + "\nKEY DETAILS ACROSS RESULTS")
        for label, case, s in d["points"]:
            print(textwrap.fill(f"{label} [{case}]: {s}", W, initial_indent="  - ", subsequent_indent="    "))
        if d["sections"]:
            print(textwrap.fill(f"Sections: {'; '.join(d['sections'])}", W, initial_indent="  - ", subsequent_indent="    "))
        if d["authorities"]:
            print(textwrap.fill(f"Cases cited: {'; '.join(d['authorities'][:6])}", W, initial_indent="  - ",
                                subsequent_indent="    "))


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
