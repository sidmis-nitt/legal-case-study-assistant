"""Build the local search index: chunks + dense vectors + BM25.

Usage:  python build_index.py            (public corpus + anything in data/user_docs/)
"""
import json
import pickle
import re
import time

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config as C
from legal_parse import chunk_opinion, clean, select_opinions

STOP = set("""a an the of to in and or for on by with at from as is was were be been are that this
which it its their his her he she they we our not no but if than then so such any all these those
there here into upon also may shall would could should has have had do does did""".split())


def tokenize(text):
    return [t for t in re.findall(r"§|[a-z0-9]+(?:\.[a-z0-9]+)*", text.lower()) if t not in STOP]


def load_user_docs():
    """Each PDF/TXT/MD in data/user_docs becomes one 'case' (firm memos, briefs, judgments)."""
    docs = []
    C.USER_DOCS.mkdir(parents=True, exist_ok=True)
    for p in sorted(C.USER_DOCS.iterdir()):
        if p.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            text = "\n".join((pg.extract_text() or "") for pg in PdfReader(p).pages)
        elif p.suffix.lower() in (".txt", ".md"):
            text = p.read_text(encoding="utf-8", errors="ignore")
        else:
            continue
        docs.append({"id": f"user:{p.name}", "case_name": p.stem.replace("_", " "), "case_name_short": "",
                     "date_filed": "", "citations": [], "citation_count": 0,
                     "court_short_name": "User document", "court_full_name": "User document",
                     "opinions": [{"type": "010combined", "opinion_text": text, "author_str": None}]})
    return docs


def main():
    t0 = time.time()
    cases = [json.loads(l) for l in open(C.RAW_CASES, encoding="utf-8")] if C.RAW_CASES.exists() else []
    cases += load_user_docs()
    print(f"{len(cases)} documents")

    chunks, case_meta = [], {}
    for case in cases:
        cid = str(case["id"])
        cites = case.get("citations") or []
        us = next((c for c in cites if " U.S. " in c or " U. S. " in c), cites[0] if cites else "")
        name = case.get("case_name") or (case.get("slug") or "").replace("-", " ").title() or f"Case {cid}"
        case_meta[cid] = {
            "case_name": name, "short": case.get("case_name_short") or "",
            "date": case.get("date_filed") or "", "court": case.get("court_full_name") or "",
            "citation": us, "cited_by": case.get("citation_count") or 0,
            "syllabus": clean(case["syllabus"])[:1500] if case.get("syllabus") not in (None, "None") else "",
        }
        year = (case.get("date_filed") or "")[:4]
        for label, author, text in select_opinions(case):
            for text_chunk, voice in chunk_opinion(text, label, C.CHUNK_WORDS, C.CHUNK_OVERLAP):
                who = f" ({author})" if author and voice == label else ""
                header = f"{case_meta[cid]['case_name']}, {us} ({case.get('court_short_name')}, {year}) - {voice}{who}"
                chunks.append({"case_id": cid, "voice": voice, "author": author if voice == label else "",
                               "header": header, "text": text_chunk})
    print(f"{len(chunks)} chunks ({time.time() - t0:.0f}s)")

    # Contextual chunk text: the case/opinion header travels with every chunk so both the
    # embedder and the reranker know *which case* and *whose voice* (majority vs dissent).
    ctx = [f"{c['header']}\n{c['text']}" for c in chunks]

    print("BM25 ...")
    bm25 = BM25Okapi([tokenize(t) for t in ctx])

    # shortcut: every build re-embeds all chunks (74 min for 28.5k chunks on a 4-core laptop CPU),
    # cache vectors per chunk once documents are added often.
    print(f"Embedding with {C.EMBED_MODEL} (CPU: about 75 minutes for the full corpus) ...")
    model = SentenceTransformer(C.EMBED_MODEL, device="cpu")
    model.max_seq_length = 384
    emb = model.encode(ctx, batch_size=64, normalize_embeddings=True, show_progress_bar=True,
                       convert_to_numpy=True).astype(np.float32)

    C.INDEX_DIR.mkdir(exist_ok=True)
    np.save(C.INDEX_DIR / "embeddings.npy", emb)
    with open(C.INDEX_DIR / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    json.dump(case_meta, open(C.INDEX_DIR / "cases.json", "w", encoding="utf-8"), ensure_ascii=False)
    with open(C.INDEX_DIR / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {C.INDEX_DIR}")


if __name__ == "__main__":
    main()
