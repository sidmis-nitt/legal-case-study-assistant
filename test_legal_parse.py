"""Self-check for the parsing and selection rules (no models needed):  python test_legal_parse.py"""
import numpy as np

from legal_parse import chunk_text, clean, extract_key_details, split_sentences, tokenize
from rag import LegalRAG, expand_query, load_index, party_alias, select

# abbreviations and paragraph numbers do not end a sentence; a closing quote stays with its sentence
assert split_sentences('The court said "the rule is clear." Then it reversed. 12. The appellant, P.W. 3, relied on '
                       'State of U.P. v. Krishna Master. We disagree.') == [
    'The court said "the rule is clear."', "Then it reversed.",
    "12. The appellant, P.W. 3, relied on State of U.P. v. Krishna Master.", "We disagree."]

# a sentence longer than a chunk is cut up and appears once, never copied into the next chunks
long_s = "Alpha " + "beta " * 298 + "gamma."
shorts = " ".join(f"This is short sentence number {i} with a few more words added to it." for i in range(8))
chunks = chunk_text(f"{long_s} {shorts} Appeal dismissed.", 150, 40)
assert sum("Alpha" in c for c in chunks) == 1 and max(len(c.split()) for c in chunks) <= 190, [len(c.split()) for c in chunks]
assert chunks[-1].endswith("Appeal dismissed.")  # a tiny tail joins the previous chunk instead of standing alone
assert chunk_text("Whoever commits murder shall be punished with death.", 150, 40) == [
    "Whoever commits murder shall be punished with death."]

# a section of the Code: punishment and definition
d = extract_key_details("Whoever, intending to take dishonestly any movable property, is said to commit theft. "
                        "Whoever commits theft shall be punished with imprisonment for three years.", statute=True)
assert list(d["key_sentences"]) == ["Punishment", "Definition"], d["key_sentences"]
assert not extract_key_details("Comments made by lawful means do not constitute an offence.", statute=True)["key_sentences"]

# a judgment: only the court's own ruling is a holding (not the High Court's), and no first word is lost
d = extract_key_details('The High Court held that the accused was guilty. In our considered view, the conviction under '
                        'Section 302 read with Section 34 IPC cannot stand. Reliance was placed on Bachan Singh v. State '
                        'of Punjab, (1980) 2 SCC 684 and AIR 1962 SC 605. The appeal is allowed.')
assert d["key_sentences"]["Holding"] == ["In our considered view, the conviction under Section 302 read with "
                                         "Section 34 IPC cannot stand."], d["key_sentences"]
assert d["key_sentences"]["Outcome"] == ["The appeal is allowed."]
assert "Outcome" not in extract_key_details("Counsel submitted that the appeal deserves to be dismissed.")["key_sentences"]
assert extract_key_details("He was charged under Section 411 of the IPC.")["sections"] == ["Section 411 of the IPC"]
assert d["sections"] == ["Section 302 read with Section 34 IPC"], d["sections"]
assert d["citations"] == ["(1980) 2 SCC 684", "AIR 1962 SC 605"], d["citations"]
assert d["cases_cited"] == ["Bachan Singh v. State of Punjab"], d["cases_cited"]

# page furniture goes; a page reference inside a citation stays
assert clean("http://JUDIS.NIC.IN SUPREME COURT OF INDIA Page 3 of 8 Smith &amp; Co. see at page 715") == \
    "Smith & Co. see at page 715"
assert tokenize("What is the punishment under Section 498A?") == ["what", "punishment", "under", "section", "498a"]

# what gets shown: relevance >= threshold, best first, 3 per document unless the question names it
chunks = [{"case_id": c} for c in "AAAAABBC"]
pool, probs = list(range(8)), np.array([.99, .98, .97, .96, .95, .9, .85, .5])
assert select(chunks, pool, probs, [], 0.8, 6) == [0, 1, 2, 5, 6]
assert select(chunks, pool, probs, ["A"], 0.8, 6) == [0, 1, 2, 3, 4, 5]
assert select(chunks, pool, probs, [], 0.99, 6) == [0] and select(chunks, pool, probs, [], 0.995, 6) == []
assert select(chunks, pool, probs, [], 0.8, 6, n=2) == [0, 1]
assert select(chunks, pool, probs, ["B"], 0.8, 6) == [5, 0, 1, 2, 6]  # a named document leads with its best passage
assert select(chunks, pool, probs, ["C"], 0.8, 6) == [0, 1, 2, 5, 6]  # ... but only if it clears the threshold
# the Code before case law: the best passages of two different sections lead, if they clear the threshold
chunks = [{"case_id": c} for c in ("sc-1", "sc-1", "sc-2", "ipc-300", "ipc-300", "ipc-299", "ipc-304")]
pool, probs = list(range(7)), np.array([.99, .98, .97, .96, .95, .94, .5])
assert select(chunks, pool, probs, [], 0.8, 4) == [3, 5, 0, 1]
# party names are matched the way people cite them
assert [party_alias(p) for p in ("Virsa Singh.", "Smt. Gian Kaur", "Machhi Singh and Others", "Mithu, Etc., Etc.",
                                 "Smt. Sarla Mudgal(Dead)", "Mrs. Rupan Deol Bajaj & Anr.")] == [
    "Virsa Singh", "Gian Kaur", "Machhi Singh", "Mithu", "Sarla Mudgal", "Rupan Deol Bajaj"]
# everyday words get the Code's terms; a question already in the Code's words is left alone
assert expand_query("Someone stole my phone") == ("Someone stole my phone (theft)", ["theft"])
assert expand_query("A drunk driver killed a pedestrian")[1] == [
    "intoxication", "murder culpable homicide", "rash or negligent act causing death"]
assert expand_query("What is the punishment for theft?") == ("What is the punishment for theft?", [])
assert expand_query("What did the kidnapper do?")[1] == []
assert expand_query("Is it hitting the right section?")[1] == ["voluntarily causing hurt"]  # known: words are matched, not meaning
# your documents sit in their own index folder, are searched with the Code and the cases, and are labelled as not law
import json, tempfile
from pathlib import Path


def fake_index(d, ids, width):
    d.mkdir()
    np.save(d / "embeddings.npy", np.ones((len(ids), width), dtype=np.float32))
    (d / "chunks.jsonl").write_text("".join(json.dumps({"case_id": i, "header": "", "text": "t"}) + "\n" for i in ids))
    (d / "cases.json").write_text(json.dumps({i: {"kind": "user" if i.startswith("user:") else "statute"} for i in ids}))


with tempfile.TemporaryDirectory() as t:
    base, user, wide = Path(t, "index"), Path(t, "index_user"), Path(t, "wide")
    fake_index(base, ["ipc-302", "ipc-300"], 4)
    emb, chunks_, cases = load_index(base, user)  # no user index yet
    assert emb.shape == (2, 4) and len(chunks_) == 2 and set(cases) == {"ipc-302", "ipc-300"}
    fake_index(user, ["user:memo.txt"], 4)
    emb, chunks_, cases = load_index(base, user)
    assert emb.shape == (3, 4) and chunks_[2]["case_id"] == "user:memo.txt" and cases["user:memo.txt"]["kind"] == "user"
    fake_index(wide, ["user:x.pdf"], 8)
    try:
        load_index(base, wide)
        raise AssertionError("a vector-width mismatch must stop loading")
    except RuntimeError as e:
        assert "8-wide" in str(e) and "4" in str(e), e
assert LegalRAG._source({"kind": "user", "citation": "memo.txt"}) == "Your document (not legal authority) · memo.txt"
# a memo that sounds like a judgment still gives no holding, punishment, sections or cases cited
memo = ("In our considered view, the conviction under Section 302 IPC cannot stand. Whoever does this shall be punished "
        "with death. Reliance was placed on Bachan Singh v. State of Punjab, (1980) 2 SCC 684. The appeal is allowed.")
assert extract_key_details(memo)["key_sentences"]  # the same text from a judgment does give details
user = {"kind": "user", "case_name": "client memo", "date": "", **LegalRAG._details(memo, "user")}
assert user["key_sentences"] == {} and user["sections"] == user["citations"] == user["cases_cited"] == [], user
law = {"kind": "judgment", "case_name": "X v. Y", "date": "1980-05-09", **LegalRAG._details(memo, "judgment")}
dg = LegalRAG._digest([user, law])
assert all(name != "client memo" for _, name, _ in dg["points"]) and dg["points"], dg["points"]
assert dg["sections"] == law["sections"] and dg["authorities"] == law["cases_cited"], dg
assert dg["sources"] == ["client memo (your document, not legal authority)", "X v. Y (1980)"], dg["sources"]
assert LegalRAG._digest([user]) == {"points": [], "sections": [], "authorities": [],
                                    "sources": ["client memo (your document, not legal authority)"]}
# your folders can be moved with environment variables; unset, they stay where they were
import importlib, os
import config
for k in ("LEGAL_RAG_USER_DOCS", "LEGAL_RAG_USER_INDEX"):
    os.environ.pop(k, None)
importlib.reload(config)
assert config.USER_DOCS == config.DATA_DIR / "user_docs" and config.USER_INDEX_DIR == config.ROOT / "index_user"
with tempfile.TemporaryDirectory() as t:
    os.environ.update(LEGAL_RAG_USER_DOCS=str(Path(t, "docs")), LEGAL_RAG_USER_INDEX=str(Path(t, "idx")))
    try:
        importlib.reload(config)
        assert (config.USER_DOCS, config.USER_INDEX_DIR) == (Path(t, "docs"), Path(t, "idx"))
    finally:
        for k in ("LEGAL_RAG_USER_DOCS", "LEGAL_RAG_USER_INDEX"):
            os.environ.pop(k)
        importlib.reload(config)

# calibrate.py loads index/ only, so your file names never reach its log; the app and search.py load both
import calibrate, rag as rag_mod
real_load, loaded = rag_mod.load_index, []
def spy_load(*dirs):
    loaded.append(real_load(*dirs))
    raise KeyboardInterrupt  # stop before the models load
rag_mod.load_index, calibrate.sys.argv = spy_load, ["calibrate.py"]
real_dirs = config.INDEX_DIR, config.USER_INDEX_DIR
with tempfile.TemporaryDirectory() as t:
    config.INDEX_DIR, config.USER_INDEX_DIR = Path(t, "index"), Path(t, "index_user")
    fake_index(config.INDEX_DIR, ["ipc-302"], 4)
    fake_index(config.USER_INDEX_DIR, ["user:secret-client.txt"], 4)
    try:
        for start in (calibrate.main, LegalRAG):
            try:
                start()
            except KeyboardInterrupt:
                pass
    finally:
        rag_mod.load_index, (config.INDEX_DIR, config.USER_INDEX_DIR) = real_load, real_dirs
(_, cal_chunks, cal_cases), (_, app_chunks, _) = loaded
assert [c["case_id"] for c in cal_chunks] == ["ipc-302"] and "user:secret-client.txt" not in cal_cases, cal_chunks
assert [c["case_id"] for c in app_chunks] == ["ipc-302", "user:secret-client.txt"], app_chunks

# a short file is skipped as too little text; OCR is suggested only for a PDF
import contextlib, io
import build_index
with tempfile.TemporaryDirectory() as t:
    config.USER_DOCS = Path(t)
    Path(t, "short.txt").write_text("only three words")
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            assert build_index.load_user_docs() == []
    finally:
        importlib.reload(config)
    assert "SKIPPED short.txt: too little text (3 words" in out.getvalue() and "OCR" not in out.getvalue(), out.getvalue()

# a broken index_user/ shows its message on the page (SystemExit used to leave the page blank)
from streamlit.testing.v1 import AppTest
with tempfile.TemporaryDirectory() as t:
    width = np.load(config.INDEX_DIR / "embeddings.npy", mmap_mode="r").shape[1]
    config.USER_INDEX_DIR = Path(t, "index_user")
    fake_index(config.USER_INDEX_DIR, ["user:x.pdf"], width + 1)
    try:
        at = AppTest.from_file(str(Path(__file__).with_name("app.py"))).run(timeout=120)
    finally:
        config.USER_INDEX_DIR = real_dirs[1]
    shown = [e.value for e in at.error] + [e.message for e in at.exception]
    assert any(f"{width + 1}-wide vectors" in s and "build_index.py --user" in s for s in shown), shown
print("ok")
