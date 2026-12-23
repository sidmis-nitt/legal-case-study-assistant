"""Retrieval engine.

Pipeline for each question:
  1. Case-name detection   - "In Joiner, what standard..." -> focus on that case
  2. Hybrid recall          - dense (bge-small) top-60  +  BM25 top-60, fused with RRF
  3. Cross-encoder rerank   - scores (question, passage) jointly -> P(relevant)
  4. Threshold + diversity  - keep passages with P >= 0.80, max 3 per case, return 5-6
  5. Key-detail extraction  - holdings / issues / tests / dispositions, statutes, citations,
                              and the 1-2 sentences in each chunk that best answer the question
"""
import json
import pickle
import re
from collections import Counter

import numpy as np

import config as C
from build_index import tokenize
from legal_parse import extract_key_details, split_sentences

_GENERIC = {"united states", "commissioner", "state", "people", "board of education", "unknown"}


def _norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


class LegalRAG:
    def __init__(self):
        from sentence_transformers import CrossEncoder, SentenceTransformer
        d = C.INDEX_DIR
        if not (d / "embeddings.npy").exists():
            raise SystemExit("Index not found - run `python build_index.py` first.")
        self.emb = np.load(d / "embeddings.npy")
        self.chunks = [json.loads(l) for l in open(d / "chunks.jsonl", encoding="utf-8")]
        self.cases = json.load(open(d / "cases.json", encoding="utf-8"))
        with open(d / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        self.embedder = SentenceTransformer(C.EMBED_MODEL, device="cpu")
        self.reranker = CrossEncoder(C.RERANK_MODEL, device="cpu", max_length=512)
        self.case_chunks = {}
        for i, c in enumerate(self.chunks):
            self.case_chunks.setdefault(c["case_id"], []).append(i)
        self._build_aliases()

    # ------------------------------------------------------------ case detection
    def _build_aliases(self):
        """'Daubert v. Merrell Dow Pharmaceuticals, Inc.' -> {'daubert v merrell dow pharmaceuticals inc',
        'daubert'}; generic party names like 'United States' are never used alone."""
        self.aliases = []
        for cid, m in self.cases.items():
            full = " ".join(_norm(m["case_name"].split(",")[0]))
            names = {full}
            for part in re.split(r"\bv\.?\b", m["case_name"].split(",")[0]):
                p = " ".join(_norm(part))
                if len(p) >= 5 and p not in _GENERIC:
                    names.add(p)
            if m["short"] and len(m["short"]) >= 5 and m["short"].lower() not in _GENERIC:
                names.add(" ".join(_norm(m["short"])))
            for n in names:
                self.aliases.append((n, cid))

    def detect_cases(self, query):
        q = " " + " ".join(_norm(query)) + " "
        hits = Counter()
        for name, cid in self.aliases:
            if f" {name} " in q:
                hits[cid] += len(name)  # longer matches = more specific
        if not hits:
            return []
        best = max(hits.values())
        return [cid for cid, v in hits.items() if v == best][:3]

    # ------------------------------------------------------------ scoring
    def _rerank(self, query, idxs):
        pairs = [(query, f"{self.chunks[i]['header']}\n{self.chunks[i]['text']}") for i in idxs]
        logits = np.asarray(self.reranker.predict(pairs, batch_size=16, activation_fn=_identity()),
                            dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-logits))  # calibrated probability 0..1

    def _key_passages(self, qvec, text, n=2):
        sents = [s for s in split_sentences(text) if len(s.split()) >= 6]
        if not sents:
            return []
        sv = self.embedder.encode(sents, normalize_embeddings=True, convert_to_numpy=True)
        order = np.argsort(-(sv @ qvec))[:n]
        return [sents[j] for j in sorted(order)]  # keep reading order

    # ------------------------------------------------------------ main entry
    def score(self, query):
        """Recall + rerank. Returns (pool chunk ids, reranker probs, cosine scores, qvec, focus cases)."""
        qvec = self.embedder.encode(C.QUERY_PREFIX + query, normalize_embeddings=True, convert_to_numpy=True)
        dense = self.emb @ qvec
        sparse = self.bm25.get_scores(tokenize(query))

        # Reciprocal Rank Fusion of the two candidate lists
        rrf = Counter()
        for ranked in (np.argsort(-dense)[:C.DENSE_CANDIDATES], np.argsort(-sparse)[:C.BM25_CANDIDATES]):
            for r, i in enumerate(ranked):
                rrf[int(i)] += 1.0 / (60 + r)
        pool = [i for i, _ in rrf.most_common(C.RERANK_CANDIDATES)]

        # If the user names a case, make sure its best passages are in the pool
        focus = self.detect_cases(query)
        for cid in focus:
            ids = self.case_chunks[cid]
            best = sorted(ids, key=lambda i: -(dense[i] + 0.02 * sparse[i]))[:15]
            pool += [i for i in best if i not in pool]
        return pool, self._rerank(query, pool), dense, qvec, focus

    def search(self, query, top_k=C.TOP_K, threshold=C.THRESHOLD):
        pool, probs, dense, qvec, focus = self.score(query)
        order = np.argsort(-probs)

        results, near_misses, per_case = [], [], Counter()
        for j in order:
            i, p = pool[j], float(probs[j])
            c = self.chunks[i]
            if p < threshold:
                if p >= 0.3 and len(near_misses) < 3:
                    near_misses.append(self._pack(i, p, dense[i], qvec))
                continue
            cap = top_k if c["case_id"] in focus else C.MAX_CHUNKS_PER_CASE  # only the named case may fill all slots
            if per_case[c["case_id"]] >= cap or len(results) >= top_k:
                continue
            per_case[c["case_id"]] += 1
            results.append(self._pack(i, p, dense[i], qvec))

        return {"query": query, "threshold": threshold, "focus_cases": [self.cases[c]["case_name"] for c in focus],
                "results": results, "near_misses": near_misses if len(results) < C.MIN_K else [],
                "digest": self._digest(results)}

    def _pack(self, i, prob, cos, qvec):
        c, m = self.chunks[i], self.cases[self.chunks[i]["case_id"]]
        return {"score": round(prob, 4), "cosine": round(float(cos), 4), "case_name": m["case_name"],
                "citation": m["citation"], "court": m["court"], "date": m["date"], "cited_by": m["cited_by"],
                "voice": c["voice"], "author": c["author"], "text": c["text"],
                "key_passages": self._key_passages(qvec, c["text"]),
                **extract_key_details(c["text"])}  # at query time: changing a cue needs no re-index

    @staticmethod
    def _digest(results):
        """Cross-chunk summary of the major legal details across all returned passages."""
        # dict.fromkeys: overlapping chunks repeat a sentence; separate opinions do not state the holding
        holdings = list(dict.fromkeys(
            (r["case_name"], s) for r in results if not r["voice"].startswith(("Dissent", "Concurrence"))
            for s in r["key_sentences"].get("Holding", [])))
        return {"holdings": holdings[:6],
                "statutes": [s for s, _ in Counter(s for r in results for s in r["statutes"]).most_common(10)],
                "authorities": [s for s, _ in Counter(s for r in results for s in r["cases_cited"]).most_common(10)],
                "cases": list(dict.fromkeys(f"{r['case_name']}, {r['citation']} ({r['date'][:4]})" for r in results))}


def _identity():
    import torch
    return torch.nn.Identity()
