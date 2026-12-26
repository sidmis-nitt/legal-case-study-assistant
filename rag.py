"""Retrieval engine.

Pipeline for each question:
  1. Focus detection        - "Section 304B" or a named case ("Bachan Singh") -> that text is always considered
     Plain words            - everyday words get the Code's own terms added ("stole" -> "theft")
  2. Hybrid recall          - dense (bge-small) top-60  +  BM25 top-60, fused with RRF
  3. Cross-encoder rerank   - scores (question, passage) jointly -> P(relevant)
  4. Threshold + diversity  - keep passages with P >= 0.80, max 3 per document, return up to 6; if fewer
                              than 5 pass, also return the closest passages above a low floor, labelled
  5. Key-detail extraction  - punishment / definition for sections; holding / issue / test / outcome for
                              judgments; sections, citations, cited cases; and the 1-2 sentences in each
                              chunk that best answer the question
"""
import json
import re
from collections import Counter

import numpy as np

import config as C
from legal_parse import extract_key_details, split_sentences, tokenize

# "section 304B", "s. 302", "u/s 420", "498A IPC" in a question
_SECTION_Q = re.compile(
    r"\b(?:sections?|secs?\.?|u/s\.?|s\.)\s*(\d{1,3})(?:\s?-\s?([a-e]{1,2})|([a-e]{1,2})|\s((?-i:[A-E]{1,2})))?\b"
    r"|\b(\d{1,3})(?:\s?-?\s?([a-e]{1,2}))?\s*(?:of\s+(?:the\s+)?)?(?:ipc|i\.p\.c|indian penal code|penal code)\b", re.I)
_OTHER_ACT = re.compile(r"\s*(?:of\s+(?:the\s+)?)?(?:cr\.?\s?p\.?\s?c|code of criminal|criminal procedure|evidence act|"
                        r"constitution|ndps|arms act|i\.?t\.? act|pocso|dowry prohibition)", re.I)
# party names that do not identify a case
_GENERIC = re.compile(r"(?:the )?(?:state|union|govt|government|central bureau|c\.?b\.?i|commissioner|director|"
                      r"collector|superintendent|inspector|municipal|national|delhi administration|n\.?c\.?t)\b", re.I)


# Everyday words -> the Code's own terms, so a plain question finds the right sections.
# Measured: "drunk driver killed a pedestrian" went from best score 0.09 to 0.99 with these terms added.
PLAIN_TERMS = [(re.compile(rx, re.I), terms) for rx, terms in [
    (r"\b(?:insan\w*|mad|madness|lunatic|mentally ill|mental (?:illness|disorder))\b", "unsoundness of mind"),
    (r"\b(?:drunk\w*|alcohol\w*|liquor|intoxicat\w*)\b", "intoxication"),
    (r"\b(?:steal\w*|stole\w*|stolen|shoplift\w*|pickpocket\w*|snatch\w*)\b", "theft"),
    (r"\b(?:hit|hits|hitting|beat\w*|slap\w*|punch\w*|kick\w*|thrash\w*)\b", "voluntarily causing hurt"),
    (r"\b(?:stick|knife|rod|weapon|gun|sword|acid)\b", "dangerous weapons or means"),
    (r"\b(?:kill\w*)\b", "murder culpable homicide"),
    (r"\bself[- ]?defen[cs]e\b|\bdefend(?:ing)? (?:myself|himself|herself|yourself|my family)\b", "right of private defence"),
    (r"\b(?:driver|driving|hit and run|road accident|car accident|ran over|run over)\b", "rash or negligent act causing death"),
    (r"\b(?:threat\w*)\b", "criminal intimidation"),
    (r"\b(?:blackmail\w*|extort\w*|ransom)\b", "extortion"),
    (r"\b(?:fraud\w*|scam\w*|duped|tricked)\b", "cheating"),
    (r"\b(?:lent|loan|borrow\w*)\b|\b(?:refus\w*|fail\w*|not) to (?:re)?pay\b|\bn[o']t return\w*", "cheating dishonest intention criminal breach of trust"),
    (r"\b(?:misus\w*|embezzl\w*|misappropriat\w*|siphon\w*)\b|\bused [\w' ]{0,20}money\b", "criminal breach of trust"),
    (r"\b(?:fake|forged)\b", "forgery"),
    (r"\b(?:broke|break|breaking) into\b|\bburglar\w*", "house-breaking house-trespass"),
    (r"\b(?:follow\w*|stalk\w*|messag\w*)\b", "stalking"),
    (r"\b(?:molest\w*|grop\w*|eve[- ]teas\w*)\b|\btouch\w* (?:her|a woman|a girl)\b", "outraging the modesty of a woman"),
    (r"\b(?:in-laws|in laws|husband'?s family)\b", "cruelty by husband or relatives of husband"),
    (r"\b(?:second marriage|marr\w* again|two wives)\b", "marrying again during lifetime of husband or wife"),
    (r"\blies about\b|\bspread\w* lies\b|\b(?:rumou?r\w*|insult\w*|slander\w*|libel\w*)\b|\bbad name\b", "defamation imputation harming reputation"),
    (r"\b(?:child|children|kid|kids|minor|minors) (?:commit\w*|did|does|do)\b", "act of a child under seven years of age"),
    (r"\b(?:jail|prison|how many years|penalty)\b", "punishment"),
]]


def expand_query(query):
    """Returns (query with the Code's terms appended, the terms added)."""
    q = query.lower()
    added = list(dict.fromkeys(t for rx, t in PLAIN_TERMS if rx.search(query) and t not in q))
    return (f"{query} ({'; '.join(added)})" if added else query), added


_TITLE = re.compile(r"^(?:(?:smt|mrs|mr|ms|dr|shri|sri|km|kumari|m/s)\.?\s+)+", re.I)
_SUFFIX = re.compile(r"(?:[\s,.(]*(?:(?:and|&)\s*)?(?:others?|ors|anr|another|etc|dead)\b[\s.)]*)+$", re.I)


def party_alias(p):
    """How people cite a party: 'Smt. Gian Kaur' -> 'Gian Kaur', 'Machhi Singh and Others' -> 'Machhi Singh'."""
    return " ".join(_SUFFIX.sub("", _TITLE.sub("", " ".join(p.split()))).split()).strip(" .,")


def select(chunks, pool, probs, focus, threshold, top_k, n=None):
    """The one rule for what is shown. Every passage must score >= threshold; at most top_k are shown,
    and at most MAX_CHUNKS_PER_CASE from one document unless the question names it. Order: documents
    named in the question, then the Code itself (the best passage of up to STATUTE_SLOTS sections),
    then everything else, best first. Returns positions in `pool`.
    n (calibration only): as if just the first n fused candidates had been reranked."""
    order = [int(j) for j in np.argsort(-probs)]
    lead = [next((j for j in order if chunks[pool[j]]["case_id"] == cid), None) for cid in focus]
    sections = {}  # ids of IPC sections start with "ipc-" (see build_index.py)
    for j in order:
        cid = chunks[pool[j]]["case_id"]
        if cid.startswith("ipc-") and cid not in sections and len(sections) < C.STATUTE_SLOTS:
            sections[cid] = j
    out, per = [], Counter()
    for j in [j for j in lead if j is not None] + list(sections.values()) + order:
        if len(out) >= top_k:
            break
        cid = chunks[pool[j]]["case_id"]
        if (j in out or probs[j] < threshold or per[cid] >= (top_k if cid in focus else C.MAX_CHUNKS_PER_CASE)
                or (n and n <= j < C.RERANK_CANDIDATES)):
            continue
        per[cid] += 1
        out.append(j)
    return out


def load_index(*dirs):
    """Reads and joins index folders (index/, then index_user/ if it exists). Returns (emb, chunks, cases)."""
    embs, chunks, cases = [], [], {}
    for d in dirs:
        if not (d / "embeddings.npy").exists():
            continue
        emb = np.load(d / "embeddings.npy")
        with open(d / "chunks.jsonl", encoding="utf-8") as f:
            part = [json.loads(l) for l in f]
        with open(d / "cases.json", encoding="utf-8") as f:
            cases.update(json.load(f))
        if len(emb) != len(part):
            raise RuntimeError(f"{d.name}/ files do not match ({len(emb)} vectors, {len(part)} passages) - run build_index.py again.")
        if embs and emb.shape[1] != embs[0].shape[1]:
            raise RuntimeError(f"{d.name}/ has {emb.shape[1]}-wide vectors but {dirs[0].name}/ has {embs[0].shape[1]}: they were "
                             f"built with different embedding models - run `python build_index.py --user` again.")
        embs.append(emb)
        chunks += part
    return (np.vstack(embs) if embs else None), chunks, cases


class LegalRAG:
    def __init__(self, user_docs=True):
        """user_docs=False searches index/ only (calibrate.py: your file names stay out of its log)."""
        import torch
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder, SentenceTransformer
        if not (C.INDEX_DIR / "embeddings.npy").exists():
            raise RuntimeError("Index not found - run `python build_index.py` first.")
        # your documents live in their own folder (not tracked by git) and are searched together with the Code and the cases
        self.emb, self.chunks, self.cases = load_index(C.INDEX_DIR, *([C.USER_INDEX_DIR] if user_docs else []))
        # the keyword index is rebuilt here (a few seconds) instead of being loaded from a pickle file
        self.bm25 = BM25Okapi([tokenize(f"{c['header']}\n{c['text']}") for c in self.chunks])
        self.embedder = SentenceTransformer(C.EMBED_MODEL, device="cpu")
        self.reranker = CrossEncoder(C.RERANK_MODEL, device="cpu", max_length=512)
        self.sigmoid = torch.nn.Sigmoid()
        self.case_chunks = {}
        for i, c in enumerate(self.chunks):
            self.case_chunks.setdefault(c["case_id"], []).append(i)
        self.statutes = np.array([i for i, c in enumerate(self.chunks) if c["case_id"].startswith("ipc-")], dtype=int)
        # A party name focuses the search only if exactly one case has it ("Bachan Singh", never "State of Punjab").
        parties = [(party_alias(p), cid) for cid, m in self.cases.items() if m["kind"] == "judgment"
                   for p in m["case_name"].split(" v. ")]
        count = Counter(p.lower() for p, _ in parties)
        self.names = [(re.compile(r"\b" + r"\s+".join(map(re.escape, p.split())) + r"\b", re.I), cid)
                      for p, cid in parties if len(p) >= 6 and count[p.lower()] == 1 and not _GENERIC.match(p)]

    # ------------------------------------------------------------ focus
    def detect_focus(self, query):
        """Documents the question names: an IPC section by number, or a case by a party name."""
        ids = []
        for m in _SECTION_Q.finditer(query):
            if _OTHER_ACT.match(query, m.end()):  # "Section 313 CrPC" is not the Penal Code
                continue
            num = m.group(1) or m.group(5)
            letter = (m.group(2) or m.group(3) or m.group(4) or m.group(6) or "").upper()
            ids.append(next((cid for cid in (f"ipc-{num}{letter}", f"ipc-{num}") if cid in self.cases), None))
        for rx, cid in self.names:
            m = rx.search(query)
            if m and m.group(0) != m.group(0).lower():  # typed with a capital, so "in chambers" is not a party
                ids.append(cid)
        return list(dict.fromkeys(i for i in ids if i))[:3]

    # ------------------------------------------------------------ scoring
    def _rerank(self, query, idxs):
        pairs = [(query, f"{self.chunks[i]['header']}\n{self.chunks[i]['text']}") for i in idxs]
        return np.asarray(self.reranker.predict(pairs, batch_size=16, activation_fn=self.sigmoid), dtype=np.float64)

    def _key_passages(self, qvec, text, n=2):
        sents = [s for s in split_sentences(text) if len(s.split()) >= 6]
        if len(sents) <= n:  # nothing to single out in a passage this short
            return []
        sv = self.embedder.encode(sents, normalize_embeddings=True, convert_to_numpy=True)
        order = np.argsort(-(sv @ qvec))[:n]
        return [sents[j] for j in sorted(order)]  # keep reading order

    def score(self, query):
        """Recall + rerank. Returns (pool chunk ids, reranker probs, cosine scores, qvec, focus document ids)."""
        focus = self.detect_focus(query)
        query = expand_query(query)[0]
        qvec = self.embedder.encode(C.QUERY_PREFIX + query, normalize_embeddings=True, convert_to_numpy=True)
        dense = self.emb @ qvec
        sparse = self.bm25.get_scores(tokenize(query))
        # only real keyword hits: with none, the "top 60" would just be the first 60 rows of the index
        keyword = [i for i in np.argsort(-sparse)[:C.BM25_CANDIDATES] if sparse[i] > 0]

        rrf = Counter()  # Reciprocal Rank Fusion of the two candidate lists
        for ranked in (np.argsort(-dense)[:C.DENSE_CANDIDATES], keyword):
            for r, i in enumerate(ranked):
                rrf[int(i)] += 1.0 / (60 + r)
        pool = [i for i, _ in rrf.most_common(C.RERANK_CANDIDATES)]

        # The Code's sections are short and few (5% of the passages), so long judgments that repeat the
        # question's words crowd them out of both lists. The closest sections always get scored.
        if len(self.statutes):
            near = self.statutes[np.argsort(-dense[self.statutes])[:C.STATUTE_CANDIDATES]]
            pool += [int(i) for i in near if i not in pool]

        # If the question names a section or a case, make sure its best passages are in the pool
        for cid in focus:
            best = sorted(self.case_chunks[cid], key=lambda i: -(dense[i] + 0.02 * sparse[i]))[:15]
            pool += [i for i in best if i not in pool]
        return pool, self._rerank(query, pool), dense, qvec, focus

    # ------------------------------------------------------------ main entry
    def search(self, query, top_k=C.TOP_K, threshold=C.THRESHOLD):
        pool, probs, _, qvec, focus = self.score(query)
        chosen = select(self.chunks, pool, probs, focus, threshold, top_k)
        closest = []
        if len(chosen) < C.MIN_RESULTS:  # too few confident passages: also show the closest ones, labelled as such
            extra = [j for j in select(self.chunks, pool, probs, focus, C.CLOSEST_FLOOR, top_k) if j not in chosen]
            closest = sorted(extra, key=lambda j: -probs[j])[:top_k - len(chosen)]
        results = [self._pack(pool[j], probs[j], qvec) for j in chosen]
        return {"query": query, "threshold": threshold, "focus": [self.cases[c]["case_name"] for c in focus],
                "added_terms": expand_query(query)[1], "results": results,
                "closest": [self._pack(pool[j], probs[j], qvec) for j in closest], "digest": self._digest(results)}

    def _pack(self, i, prob, qvec):
        c, m = self.chunks[i], self.cases[self.chunks[i]["case_id"]]
        return {"score": round(float(prob), 4), **m, "source": self._source(m), "text": c["text"],
                "key_passages": self._key_passages(qvec, c["text"]),
                **self._details(c["text"], m["kind"])}

    @staticmethod
    def _details(text, kind):
        """Key sentences, sections and cited cases, extracted at query time (changing a cue needs no re-index).
        Your own documents are not law: nothing is extracted from them, so nothing in them reads as a holding."""
        if kind == "user":
            return {"key_sentences": {}, "sections": [], "citations": [], "cases_cited": []}
        return extract_key_details(text, statute=kind == "statute")

    @staticmethod
    def _source(m):
        """One line saying where a passage comes from."""
        if m["kind"] == "user":
            return f"Your document (not legal authority) · {m['citation']}"
        if m["kind"] != "judgment":
            return f"{m['case_name']} · {m['citation']}"
        return " · ".join(b for b in (m["case_name"], m["court"], m["date"][:4], m["citation"],
                                      m["outcome"] and f"outcome recorded: {m['outcome']}") if b)

    @staticmethod
    def _digest(results):
        """The major details across all returned passages."""
        # dict.fromkeys: overlapping chunks repeat a sentence
        points = list(dict.fromkeys((label, r["case_name"], s) for r in results for label in ("Punishment", "Holding")
                                    for s in r["key_sentences"].get(label, [])))
        return {"points": points[:6],
                "sections": [s for s, _ in Counter(s for r in results for s in r["sections"]).most_common(10)],
                "authorities": [s for s, _ in Counter(s for r in results for s in r["cases_cited"]).most_common(10)],
                "sources": list(dict.fromkeys(r["case_name"] + (" (your document, not legal authority)" if r["kind"] == "user"
                                                                else f" ({r['date'][:4]})" if r["date"] else "")
                                              for r in results))}
