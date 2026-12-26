"""Threshold calibration on questions whose correct document is known.

For each threshold it reports:
  hit@6       - the expected section or judgment is among the returned passages
  from-gold   - share of returned passages that come from that document (a *lower bound* on
                precision: other judgments on the same point are usually relevant too)
  avg_n       - average number of passages returned
  empty       - questions that got nothing back
  neg_fp      - average passages returned for out-of-scope questions (should be ~0)
It also prints how small the rerank pool can be, and cosine-similarity stats that show why the
threshold belongs on the reranker.

  python calibrate.py [reranker-model]      e.g. BAAI/bge-reranker-base
"""
import re
import sys
import time

import numpy as np

import config as C
from rag import LegalRAG, select

# (question, expected document: an IPC section number, or a party name that only one judgment has)
GOLD = [
    ("What is the punishment for murder?", "302"),
    ("When does culpable homicide amount to murder?", "300"),
    ("How does the Code define theft?", "378"),
    ("What is the punishment for cheating and dishonestly inducing delivery of property?", "420"),
    ("When is the death of a married woman treated as a dowry death?", "304B"),
    ("What is the offence of cruelty to a wife by her husband or his relatives?", "498A"),
    ("When are several persons liable for an act done in furtherance of their common intention?", "34"),
    ("What is the punishment for criminal conspiracy?", "120B"),
    ("What is the punishment for abetment of suicide?", "306"),
    ("What is the punishment for an attempt to murder?", "307"),
    ("How is the offence of rape defined?", "375"),
    ("What is defamation, and what are the exceptions to it?", "499"),
    ("When does the right of private defence of the body extend to causing death?", "100"),
    ("Is an act done by a person of unsound mind an offence?", "84"),
    ("What is criminal breach of trust?", "405"),
    ("When does theft become robbery?", "390"),
    ("What is the punishment for causing death by a rash or negligent act?", "304A"),
    ("What is sedition?", "124A"),
    ("Is every member of an unlawful assembly guilty of an offence committed in pursuit of its common object?", "149"),
    ("What is kidnapping from lawful guardianship?", "361"),
    ("What is the punishment for criminal intimidation?", "506"),
    ("Can a child under seven years of age commit an offence?", "82"),
    ("How does the Code define extortion?", "383"),
    ("What counts as grievous hurt?", "320"),
    ("What does Section 511 IPC provide?", "511"),
    ("Explain section 96 of the Indian Penal Code.", "96"),
    ("Can a husband who shot his wife's lover rely on grave and sudden provocation to reduce murder to culpable homicide?", "Nanavati"),
    ("What must the prosecution prove about the bodily injury to bring a case under the third clause of Section 300?", "Virsa Singh"),
    ("In what kinds of cases may the death sentence be imposed as the rarest of rare?", "Machhi Singh"),
    ("Does the right to life include a right to die, so that punishing abetment of suicide is unconstitutional?", "Gian Kaur"),
    ("Is a mandatory death sentence for murder committed by a life convict constitutional?", "Mithu"),
    ("Is the offence of sedition consistent with the freedom of speech?", "Kedar Nath"),
    ("How should a court treat the testimony of a rape victim, and does it need corroboration?", "Gurmit Singh"),
    ("What must the police do before arresting a husband accused of cruelty for dowry?", "Arnesh Kumar"),
    ("Is the offence of adultery constitutionally valid?", "Joseph Shine"),
    ("When is a doctor criminally liable for a patient's death caused by negligence?", "Jacob Mathew"),
    ("When does preparation end and an attempt to cheat begin?", "Abhayanand"),
    ("What distinguishes cheating from a mere breach of contract?", "Hridaya Ranjan"),
    ("Who bears the burden of proving insanity as a defence, and to what standard?", "Dahyabhai"),
    ("Does drunkenness excuse a killing or reduce murder to a lesser offence?", "Basdev"),
    ("Can a member of an unlawful assembly be convicted of murder without proof that he struck a blow?", "Masalti"),
    ("Is temporarily taking a file out of an office and returning it theft?", "Pyare Lal"),
]
NEGATIVE = [
    "What is a good recipe for chocolate chip cookies?",
    "How do I file a GST return?",
    "What is the capital gains tax rate on shares?",
    "Best exercises for lower back pain",
    "How do I register a trademark for my bakery logo?",
]
THRESHOLDS = [0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]


def main():
    if len(sys.argv) > 1:
        C.RERANK_MODEL = sys.argv[1]  # try another reranker without editing config.py
    rag = LegalRAG(user_docs=False)  # measures the Code and the cases only; your documents never reach the log

    def resolve(key):
        """Expected documents are matched by id, so a different case with a similar name never counts."""
        ids = [f"ipc-{key}"] if f"ipc-{key}" in rag.cases else [
            cid for cid, m in rag.cases.items()
            if m["kind"] == "judgment" and re.search(rf"\b{re.escape(key)}\b", m["case_name"], re.I)]
        if len(ids) != 1:
            raise SystemExit(f"Test setup: {key!r} matches {len(ids)} documents; it must match exactly one.")
        return ids[0]

    gold = [(q, resolve(k)) for q, k in GOLD]

    def doc(pool, j):
        return rag.chunks[pool[j]]["case_id"]

    def hit_rate(sels):
        return sum(g in docs for g, docs in sels) / len(sels)

    # Printed per question, so a run that gets killed still leaves usable results.
    print(f"reranker: {C.RERANK_MODEL}\nPer-question (threshold {C.THRESHOLD:.2f}):", flush=True)
    scored = []
    for q, g in gold:
        t0 = time.time()
        pool, probs, dense, _, focus = rag.score(q)
        scored.append((g, pool, probs, dense, focus))
        sel = select(rag.chunks, pool, probs, focus, C.THRESHOLD, C.TOP_K)
        top = rag.cases[doc(pool, sel[0])]["case_name"][:44] if sel else "-"
        print(f"  {'OK  ' if g in [doc(pool, j) for j in sel] else 'MISS'} n={len(sel)} max={probs.max():.2f} "
              f"{time.time() - t0:>4.1f}s  want={rag.cases[g]['case_name'][:40]:<40} top1={top}", flush=True)
    neg = [rag.score(q) for q in NEGATIVE]

    def pick(t, n=None):
        return [(g, [doc(pool, j) for j in select(rag.chunks, pool, probs, focus, t, C.TOP_K, n)])
                for g, pool, probs, _, focus in scored]

    at = pick(C.THRESHOLD)
    for kind, label in (("ipc-", "IPC sections"), ("sc-", "judgments")):
        part = [(g, d) for g, d in at if g.startswith(kind)]
        print(f"\n{label}: expected document returned for {sum(g in d for g, d in part)} of {len(part)} questions", end="")
    print(f"\n\n{'thr':>5} {'hit@6':>7} {'from-gold':>10} {'avg_n':>6} {'empty':>6} {'neg_fp':>7}")
    for t in THRESHOLDS:
        sels = pick(t)
        share = [np.mean([d == g for d in docs]) for g, docs in sels if docs]
        fp = np.mean([len(select(rag.chunks, p, pr, f, t, C.TOP_K)) for p, pr, _, _, f in neg])
        print(f"{t:>5.2f} {hit_rate(sels):>7.0%} {np.mean(share) if share else 0:>10.0%} "
              f"{np.mean([len(d) for _, d in sels]):>6.1f} {sum(not d for _, d in sels):>6d} {fp:>7.2f}")

    print(f"\nRerank pool size at threshold {C.THRESHOLD:.2f} (a smaller pool means a faster search):")
    for n in (10, 15, 20, C.RERANK_CANDIDATES):
        sels = pick(C.THRESHOLD, n)
        print(f"  top {n:>2}: hit@6 {hit_rate(sels):.0%}  avg_n {np.mean([len(d) for _, d in sels]):.1f}")

    gold_cos, other_cos, gold_p, other_p = [], [], [], []
    for g, pool, probs, dense, _ in scored:
        for j, i in enumerate(pool):
            (gold_cos if doc(pool, j) == g else other_cos).append(dense[i])
            (gold_p if doc(pool, j) == g else other_p).append(probs[j])

    def stats(x):
        x = np.asarray(x)
        return f"median {np.median(x):.3f}  p10 {np.percentile(x, 10):.3f}  p90 {np.percentile(x, 90):.3f}"
    print("\nCosine similarity  gold chunks:", stats(gold_cos), "| other:", stats(other_cos))
    print("Reranker prob      gold chunks:", stats(gold_p), "| other:", stats(other_p))
    print(f"Share of gold chunks with cosine >= 0.80: {np.mean(np.asarray(gold_cos) >= 0.8):.0%}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
