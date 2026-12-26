"""Build the local search index: chunks + dense vectors.

Usage:  python build_index.py          index/ (IPC sections + Supreme Court judgments), then index_user/
        python build_index.py --user   only index_user/ (anything in data/user_docs/; takes seconds)
Your documents never go into index/, which is tracked by git.
"""
import json
import os
import re
import shutil
import sys
import time

import numpy as np
from sentence_transformers import SentenceTransformer

import config as C
from legal_parse import chunk_text, clean

SMALL = {"of", "and", "the", "for", "alias", "through", "by", "in", "on", "to"}


def name(s):
    """Party names are stored in capitals: 'STATE OF U.P.' -> 'State of U.P.'"""
    words = re.sub(r"\s+\.(?=\s|$)", "", (s or "").replace("\\/", "/").strip('" ')).split()
    return " ".join(w.lower() if w.lower() in SMALL and i else w.title() for i, w in enumerate(words)).strip(" ,")


def load_user_docs():
    """Each PDF/TXT/MD in data/user_docs becomes one document (firm memos, briefs, judgments)."""
    docs = []
    C.USER_DOCS.mkdir(parents=True, exist_ok=True)
    for p in sorted(C.USER_DOCS.iterdir()):
        try:
            if p.suffix.lower() == ".pdf":
                from pypdf import PdfReader
                text = "\n".join((pg.extract_text() or "") for pg in PdfReader(p).pages)
            elif p.suffix.lower() in (".txt", ".md"):
                text = p.read_text(encoding="utf-8", errors="ignore")
            else:
                continue
        except Exception as e:  # one unreadable file must not stop a long build
            print(f"SKIPPED {p.name}: cannot be read ({type(e).__name__}: {e})")
            continue
        if len(text.split()) < 20:
            hint = " (a scanned PDF needs OCR first)" if p.suffix.lower() == ".pdf" else ""
            print(f"SKIPPED {p.name}: too little text ({len(text.split())} words; at least 20 needed){hint}")
            continue
        docs.append({"id": f"user:{p.name}", "kind": "user", "case_name": p.stem.replace("_", " "), "citation": p.name,
                     "court": "Your document", "date": "", "outcome": "", "note": "", "text": text})
    return docs


def load_documents():
    docs = []
    with open(C.RAW_IPC, encoding="utf-8") as f:
        for s in json.load(f):
            docs.append({"id": f"ipc-{s['section']}", "kind": "statute",
                         "case_name": f"Section {s['section']} IPC - {s['title'].strip(' -.')}",
                         "citation": f"Indian Penal Code, 1860, Chapter {s['chapter']}: {s['chapter_title'].strip().capitalize()}",
                         "court": "", "date": "", "outcome": "", "text": s["text"],
                         "note": "" if s["source"] == "full text" else
                                 "Main sentence only: explanations or illustrations may be missing."})
    with open(C.RAW_JUDGMENTS, encoding="utf-8") as f:
        for j in map(json.loads, f):
            d = (j["date"] or "").split("-")  # stored as DD-MM-YYYY
            # older judgments carry their law-report citation in the header; newer ones only a case number
            cite = re.search(r"CITATION:\s*(.{5,80}?)\s+(?:CITATOR INFO|ACT:|HEADNOTE:|BENCH:|JUDGMENT:)", j["text"])
            case_no = " ".join((j["case_no"] or "").split())
            docs.append({"id": f"sc-{j['id']}", "kind": "judgment", "case_name": f"{name(j['pet'])} v. {name(j['res'])}",
                         "citation": " ".join(cite.group(1).split()) if cite else case_no if re.search("[A-Za-z]", case_no) else "",
                         "court": "Supreme Court of India", "date": "-".join(reversed(d)) if len(d) == 3 else "",
                         "outcome": (j["outcome"] or "").strip(), "note": "", "text": j["text"]})
    return docs


def embed(texts):
    model = SentenceTransformer(C.EMBED_MODEL, device="cpu")
    model.max_seq_length = 384
    # Measured on a 4-core laptop: 2 processes x 2 threads embed chunks of this size about twice as fast as 1 x 4.
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "2"  # inherited by the worker processes
    if len(texts) < 2000:  # a few user documents: starting worker processes would take longer than the work
        return model.encode(texts, batch_size=32, normalize_embeddings=True).astype(np.float32)
    pool = model.start_multi_process_pool(["cpu"] * 2)
    out, t0 = [], time.time()
    try:
        for i in range(0, len(texts), 512):
            out.append(model.encode(texts[i:i + 512], pool=pool, batch_size=32, chunk_size=64, normalize_embeddings=True))
            done = min(i + 512, len(texts))
            rate = done / (time.time() - t0)
            print(f"  embedded {done:,}/{len(texts):,}  ({rate:.1f} chunks/s, about {(len(texts) - done) / rate / 60:.0f} min left)",
                  flush=True)
    finally:
        model.stop_multi_process_pool(pool)
    return np.vstack(out).astype(np.float32)


def build(docs, out_dir):
    """Chunks and embeds `docs` into out_dir. No documents -> out_dir is removed."""
    t0 = time.time()
    if not docs:
        shutil.rmtree(out_dir, ignore_errors=True)
        print(f"No documents -> {out_dir} removed", flush=True)
        return
    chunks, meta = [], {}
    for doc in docs:
        meta[doc["id"]] = {k: doc[k] for k in ("kind", "case_name", "citation", "court", "date", "outcome", "note")}
        # The heading travels with every chunk, so the embedder and the reranker know which section or case it is.
        where = f"{doc['court']}, {doc['date'][:4]}" if doc["kind"] == "judgment" else doc["citation"]
        header = f"{doc['case_name']} ({where})"
        chunks += [{"case_id": doc["id"], "header": header, "text": t}
                   for t in chunk_text(clean(doc["text"]), C.CHUNK_WORDS, C.CHUNK_OVERLAP)]
    print(f"{len(docs):,} documents -> {len(chunks):,} chunks, {sum(len(c['text'].split()) for c in chunks):,} words "
          f"({time.time() - t0:.0f}s)", flush=True)

    # shortcut: every build re-embeds all chunks, cache vectors per chunk once documents are added often.
    print(f"Embedding with {C.EMBED_MODEL} ...", flush=True)
    emb = embed([f"{c['header']}\n{c['text']}" for c in chunks])

    # Written to a temporary folder and swapped in at the end: an interrupted build never leaves mixed files.
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    np.save(tmp / "embeddings.npy", emb)
    with open(tmp / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(tmp / "cases.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    shutil.rmtree(out_dir, ignore_errors=True)
    tmp.rename(out_dir)
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {out_dir}", flush=True)


def main():
    if "--user" not in sys.argv[1:]:
        build(load_documents(), C.INDEX_DIR)
    build(load_user_docs(), C.USER_INDEX_DIR)


if __name__ == "__main__":
    main()
