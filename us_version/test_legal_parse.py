"""Self-check for the parsing rules (no models needed):  python test_legal_parse.py"""
from legal_parse import chunk_opinion, clean, extract_key_details, split_sentences

# legal abbreviations must not end a sentence
assert split_sentences("See Daubert v. Merrell Dow, 509 U. S. 579 (1993). We affirm.") == [
    "See Daubert v. Merrell Dow, 509 U. S. 579 (1993).", "We affirm."]

# only the court's own ruling is a holding: not a lower court's, not an older rule
d = extract_key_details("The Court of Appeals held that the evidence was admissible. "
                        "We have held that immunity turns on subjective good faith. "
                        "We hold that abuse of discretion is the appropriate standard. "
                        "See the Fourth Amendment and 15 U. S. C. § 2605(e).")
assert d["key_sentences"]["Holding"] == ["We hold that abuse of discretion is the appropriate standard."]
assert d["statutes"] == ["Fourth Amendment", "15 U. S. C. § 2605(e)"], d["statutes"]

# a combined opinion is split where the dissent starts, and the two voices never share a chunk
text = "The judgment is affirmed. " * 30 + "\nJustice Stevens, dissenting.\n" + "I would reverse. " * 30
assert [voice for _, voice in chunk_opinion(text, "Opinion", 220, 40)] == ["Opinion", "Dissent"]

assert clean("Water &amp; Light [*123] Dept, 15 U.S.C. &#167; 1") == "Water & Light Dept, 15 U.S.C. § 1"
print("ok")
