"""Threshold calibration on questions with a known 'gold' case.

For each threshold it reports:
  hit@k      - the gold case appears among the returned passages
  gold-prec  - share of returned passages that come from the gold case (a *lower bound*
               on precision: other cases discussing the same doctrine are often relevant too)
  avg_n      - average number of passages returned
  neg_fp     - average passages returned for out-of-scope questions (should be ~0)
It also prints how small the rerank pool can be, and cosine-similarity stats that show why the
threshold belongs on the reranker.

  python calibrate.py [reranker-model]      e.g. BAAI/bge-reranker-base
"""
import sys
import time

import numpy as np

import config as C
from rag import LegalRAG

GOLD = [
    ("When are government officials entitled to qualified immunity from civil damages?", "Harlow v. Fitzgerald"),
    ("Is evidence obtained as a result of an unlawful arrest admissible, fruit of the poisonous tree?", "Wong Sun"),
    ("Can a defendant challenge false statements in a search warrant affidavit?", "Franks v. Delaware"),
    ("What standard of review do appellate courts apply to reasonable suspicion and probable cause determinations?", "Ornelas"),
    ("Does an officer's ulterior motive make a traffic stop unconstitutional if there was probable cause?", "Whren"),
    ("What counts as interrogation, or its functional equivalent, for Miranda purposes?", "Rhode Island v. Innis"),
    ("Does a state official's negligence deprive a person of liberty under the Due Process Clause?", "Daniels v. Williams"),
    ("What standard applies to prison regulations that burden inmates' constitutional rights?", "Turner v. Safley"),
    ("Is it constitutional to execute offenders who were under 18 when they committed the crime?", "Roper v. Simmons"),
    ("When may a court dismiss a case under the doctrine of forum non conveniens?", "Gulf Oil"),
    ("What standard of review applies to a trial court's decision to exclude expert testimony?", "Joiner"),
    ("Does the inevitable discovery exception to the exclusionary rule apply?", "Nix v. Williams"),
    ("Must police stop questioning a suspect who makes an ambiguous reference to a lawyer?", "Davis v. United States"),
    ("Is a deliberate two-step interrogation with midstream Miranda warnings valid?", "Missouri v. Seibert"),
    ("In a diversity case, does the Federal Rule on service of process apply instead of state law under Erie?", "Hanna v. Plumer"),
    ("When is a punitive damages award so excessive that it violates due process?", "State Farm"),
    ("Does the FDA have authority to regulate tobacco products?", "Brown & Williamson"),
    ("Is the habeas corpus statute of limitations subject to equitable tolling?", "Holland v. Florida"),
    ("Does defense counsel have a duty to communicate formal plea offers to the defendant?", "Missouri v. Frye"),
    ("Is the residual clause of the Armed Career Criminal Act unconstitutionally vague?", "Johnson v. United States"),
    ("Is there aiding and abetting liability in private suits under Section 10(b)?", "Central Bank of Denver"),
    ("Can excessive force against a prisoner violate the Eighth Amendment without serious injury?", "Hudson v. McMillian"),
    ("Does a state minimum wage law for women violate freedom of contract?", "West Coast Hotel"),
    ("Can a state sterilize habitual criminals consistent with equal protection?", "Skinner v. Oklahoma"),
]
NEGATIVE = [
    "What is a good recipe for chocolate chip cookies?",
    "How do I register a trademark for my bakery logo in India?",
    "What is the capital gains tax rate on cryptocurrency in Germany in 2025?",
    "Best exercises for lower back pain",
]
THRESHOLDS = [0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]


def select(rag, pool, probs, focus, t, n=None):
    """n: use only the first n fused candidates, to see how small the rerank pool can be."""
    out, per = [], {}
    for j in np.argsort(-probs):
        i = pool[j]
        cid = rag.chunks[i]["case_id"]
        cap = C.TOP_K if cid in focus else C.MAX_CHUNKS_PER_CASE
        if probs[j] < t or per.get(cid, 0) >= cap or len(out) >= C.TOP_K or (n and n <= j < C.RERANK_CANDIDATES):
            continue
        per[cid] = per.get(cid, 0) + 1
        out.append(i)
    return out


def main():
    if len(sys.argv) > 1:
        C.RERANK_MODEL = sys.argv[1]  # try another reranker without editing config.py
    rag = LegalRAG()

    def is_gold(i, g):
        return g.lower() in rag.cases[rag.chunks[i]["case_id"]]["case_name"].lower()

    def hit_rate(sels):
        return sum(any(is_gold(i, g) for i in sel) for g, sel in sels) / len(sels)

    # Printed per question, so a run that gets killed still leaves usable results.
    print(f"reranker: {C.RERANK_MODEL}\nPer-question (threshold {C.THRESHOLD:.2f}):", flush=True)
    scored = []
    for q, g in GOLD:
        t0 = time.time()
        pool, probs, dense, _, focus = rag.score(q)
        scored.append((g, pool, probs, dense, focus))
        sel = select(rag, pool, probs, focus, C.THRESHOLD)
        top = rag.cases[rag.chunks[sel[0]]["case_id"]]["case_name"][:40] if sel else "-"
        print(f"  {'OK  ' if any(is_gold(i, g) for i in sel) else 'MISS'} n={len(sel)} max={probs.max():.2f} "
              f"{time.time() - t0:>4.0f}s  gold={g:<25} top1={top}", flush=True)
    neg = [rag.score(q) for q in NEGATIVE]

    print(f"\n{'thr':>5} {'hit@6':>7} {'gold-prec':>10} {'avg_n':>6} {'empty':>6} {'neg_fp':>7}")
    for t in THRESHOLDS:
        sels = [(g, select(rag, pool, probs, focus, t)) for g, pool, probs, _, focus in scored]
        precs = [np.mean([is_gold(i, g) for i in sel]) for g, sel in sels if sel]
        fp = np.mean([len(select(rag, p, pr, f, t)) for p, pr, _, _, f in neg])
        print(f"{t:>5.2f} {hit_rate(sels):>7.0%} {np.mean(precs) if precs else 0:>10.0%} "
              f"{np.mean([len(s) for _, s in sels]):>6.1f} {sum(not s for _, s in sels):>6d} {fp:>7.2f}")

    print(f"\nRerank pool size at threshold {C.THRESHOLD:.2f} (a smaller pool means a faster search):")
    for n in (10, 15, 20, C.RERANK_CANDIDATES):
        sels = [(g, select(rag, pool, probs, focus, C.THRESHOLD, n)) for g, pool, probs, _, focus in scored]
        print(f"  top {n:>2}: hit@6 {hit_rate(sels):.0%}  avg_n {np.mean([len(s) for _, s in sels]):.1f}")

    gold_cos, other_cos, gold_p, other_p = [], [], [], []
    for g, pool, probs, dense, _ in scored:
        for i, p in zip(pool, probs):
            (gold_cos if is_gold(i, g) else other_cos).append(dense[i])
            (gold_p if is_gold(i, g) else other_p).append(p)

    def stats(x):
        x = np.asarray(x)
        return f"median {np.median(x):.3f}  p10 {np.percentile(x, 10):.3f}  p90 {np.percentile(x, 90):.3f}"
    print("\nCosine similarity  gold chunks:", stats(gold_cos), "| other:", stats(other_cos))
    print("Reranker prob      gold chunks:", stats(gold_p), "| other:", stats(other_p))
    print(f"Share of gold chunks with cosine >= 0.80: {np.mean(np.asarray(gold_cos) >= 0.8):.0%}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
