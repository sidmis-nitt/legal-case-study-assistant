"""Self-check for the parsing and selection rules (no models needed):  python test_legal_parse.py"""
import numpy as np

from legal_parse import chunk_text, clean, extract_key_details, split_sentences, tokenize
from rag import expand_query, party_alias, select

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
print("ok")
