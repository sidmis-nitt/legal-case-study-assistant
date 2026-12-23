"""Download the Indian criminal-law corpus from free public sources (no login needed).

1. Indian Penal Code, 1860 - every section, merged from two public copies:
     github.com/civictech-India/Indian-Law-Penal-Code-Json  (all 575 sections, newer, but only the main sentence)
     huggingface.co/datasets/Rish871/ipc_sections_db        (older edition with explanations and illustrations)
2. Supreme Court of India criminal judgments that turn on IPC sections, picked from
   huggingface.co/datasets/sinhal/Indian_Supreme_Court_Judgments (41,839 judgments, 581 MB,
   downloaded once into the Hugging Face cache).

Usage:  python fetch_data.py [--words 1500000]      --words = total size of the judgments to keep
"""
import argparse
import difflib
import json
import re
import time
from collections import Counter

import requests

import config as C

IPC_URL = "https://raw.githubusercontent.com/civictech-India/Indian-Law-Penal-Code-Json/main/ipc.json"
IPC_FULL = "https://datasets-server.huggingface.co/rows?dataset=Rish871/ipc_sections_db&config=default&split=train"
JUDGMENTS = "sinhal/Indian_Supreme_Court_Judgments"
PARQUET = f"https://huggingface.co/api/datasets/{JUDGMENTS}/parquet/default/train"
KEEP = ["csv_id", "pet", "res", "case_no", "judgment_dates", "outcome", "bench", "full_text"]

# How many judgments to take for each IPC section, most litigated first.
SECTIONS = [("302", 22), ("376", 20), ("498A", 16), ("420", 16), ("304", 14), ("304B", 14), ("306", 14), ("307", 12),
            ("149", 12), ("120B", 12), ("34", 10), ("300", 10), ("406", 10), ("304A", 8), ("354", 8), ("409", 8),
            ("326", 6), ("363", 6), ("366", 6), ("364A", 6), ("392", 6), ("395", 6), ("467", 6), ("471", 6),
            ("201", 6), ("499", 6), ("84", 6), ("100", 6), ("107", 5), ("506", 5), ("324", 4), ("323", 4),
            ("396", 4), ("397", 4), ("468", 4), ("411", 4), ("379", 4), ("384", 4), ("153A", 4), ("109", 4),
            ("511", 4), ("377", 4), ("494", 4), ("124A", 3), ("295A", 3), ("96", 3), ("509", 3), ("497", 3),
            ("193", 3), ("353", 3), ("186", 2)]

# Landmark decisions people ask for by name: (petitioner contains, respondent contains, year).
LANDMARKS = [("NANAVATI", "MAHARASHTRA", 1961), ("VIRSA SINGH", "PUNJAB", 1958), ("BACHAN SINGH", "PUNJAB", 1980),
             ("MACHHI SINGH", "PUNJAB", 1983), ("GIAN KAUR", "PUNJAB", 1996), ("MITHU", "PUNJAB", 1983),
             ("JAGMOHAN SINGH", "", 1972), ("KEDAR NATH", "BIHAR", 1962), ("TUKARAM", "MAHARASHTRA", 1978),
             ("PUNJAB", "GURMIT SINGH", 1996), ("ARNESH KUMAR", "BIHAR", 2014), ("SUSHIL KUMAR SHARMA", "UNION", 2005),
             ("RAJESH SHARMA", "", 2017), ("JOSEPH SHINE", "UNION", 2018), ("INDEPENDENT THOUGHT", "UNION", 2017),
             ("JACOB MATHEW", "PUNJAB", 2005), ("ALISTER", "MAHARASHTRA", 2012), ("RUPAN DEOL", "", 1995),
             ("PYARE LAL", "RAJASTHAN", 1962), ("MEHRA", "RAJASTHAN", 1957), ("ABHAYANAND", "BIHAR", 1961),
             ("MAHARASHTRA", "YAKUB", 1980), ("OM PARKASH", "PUNJAB", 1961), ("DAHYABHAI", "GUJARAT", 1964),
             ("BASDEV", "PEPSU", 1956), ("PANDURANG", "HYDERABAD", 1954), ("MIZAJI", "", 1958), ("MASALTI", "", 1964),
             ("KANS RAJ", "PUNJAB", 2000), ("SATVIR SINGH", "PUNJAB", 2001), ("DARSHAN SINGH", "PUNJAB", 2010),
             ("HRIDAYA RANJAN", "BIHAR", 2000), ("SANTOSH KUMAR", "MAHARASHTRA", 2009), ("SHRADDANANDA", "KARNATAKA", 2008),
             ("SHARAD BIRDHI", "MAHARASHTRA", 1984), ("SARLA MUDGAL", "UNION", 1995), ("LILY THOMAS", "", 2000),
             ("PREETI GUPTA", "JHARKHAND", 2010), ("KHUSHBOO", "KANNIAMMAL", 2010), ("UDESHI", "MAHARASHTRA", 1964),
             ("AVEEK SARKAR", "WEST BENGAL", 2014), ("RAMESHWAR", "RAJASTHAN", 1951), ("BHARWADA", "GUJARAT", 1983),
             ("ANDHRA PRADESH", "PUNNAYYA", 1976), ("ANDA", "RAJASTHAN", 1965), ("RAJWANT SINGH", "KERALA", 1966),
             ("PULICHERLA", "", 2006), ("SURINDER KUMAR", "CHANDIGARH", 1989), ("RAMESH KUMAR", "CHHATTISGARH", 2001),
             ("SUBRAMANIAN SWAMY", "UNION", 2016)]
LANDMARK_WORDS = 400_000  # landmark judgments are long; cap their share of the corpus

# "Section 304B", "u/s 302", "302/34", "Sections 302 and 149" -> section numbers
REF = re.compile(r"(?:[Ss]ections?|[Ss]ecs?\.|\b[Ss]\.|u/s\.?|[/,]|\band|\bwith)\s*(\d{1,3})(?!\d)(?:[\s-]?([A-D])\b)?")
ORDINALS = {"first", "firstly", "secondly", "thirdly", "fourthly", "fifthly", "sixthly", "seventhly", "eighthly"}
PENALTY = re.compile(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fourteen|fifteen|twenty|"
                     r"hundred|thousand|death|life|months?|years?|fine|simple|rigorous)\b")


# ---------------------------------------------------------------- Indian Penal Code
def squash(s):
    """Letters only, with the spelling differences between the two IPC copies ironed out."""
    s = s.lower().replace("defense", "defence").replace("offense", "offence").replace("moveable", "movable")
    return re.sub(r"[^a-z]", "", s)


def strip_title(body, title):
    """The fuller copy repeats the section title before the text."""
    n, i = len(re.sub(r"[^A-Za-z]", "", title)), 0
    while n and i < len(body):
        n -= body[i].isalpha()
        i += 1
    return body[i:].lstrip(" .:-") if squash(body[:i]) == squash(title) else body


def tidy(body):
    """Drop the amendment marks of a printed bare act: footnote numbers before '[', the brackets, '***'."""
    return re.sub(r"\s+([,.;:])", r"\1", " ".join(re.sub(r"\b\d{1,3}\s*(?=\[)|[\[\]]|\*{2,}", " ", body).split()))


def same_version(short, text):
    """True when the fuller, older copy says the same as the newer main sentence: identical, or differing
    only by a typo or by clause labels ("Secondly") the newer copy drops. A changed term or amount of
    punishment always fails, so an amended punishment is never replaced by the old one."""
    a, b = squash(short), squash(text)
    if a in b:
        return True
    want = PENALTY.findall(short.lower())
    if want != PENALTY.findall(" ".join(text.split()[:len(short.split()) + 20]).lower())[:len(want)]:
        return False
    ops = difflib.SequenceMatcher(None, a, b[:len(a) + 200], autojunk=False).get_opcodes()
    typos = [(a[i1:i2], b[j1:j2]) for tag, i1, i2, j1, j2 in ops if tag != "equal" and i1 < len(a)
             and b[j1:j2] not in ORDINALS]
    return len(typos) <= 2 and all(len(x) <= 2 and len(y) <= 2 for x, y in typos)


def fetch_ipc():
    """Every section from the newer copy; the full text from the older copy where the two agree."""
    base = requests.get(IPC_URL, timeout=60).json()
    full, offset = {}, 0
    while True:
        rows = requests.get(f"{IPC_FULL}&offset={offset}&length=100", timeout=120).json()["rows"]
        for r in (x["row"] for x in rows):
            # "Content: 300. Murder ..." or, for inserted sections, "Content: 30  [34. Acts done ..."
            m = re.match(r"Content:\s*(?:\d+\s*(?=\[))?(\[?)\s*(\d+[A-Z]{0,2})\.\s*", r["description"])
            if not m:
                continue
            full[m.group(2)] = tidy(re.sub(r"\s*-{5,}\s*$", "", strip_title(r["description"][m.end():], r["title"])))
        offset += len(rows)
        if len(rows) < 100:
            break
    out, used = [], Counter()
    for s in base:
        num = re.sub(r"[^0-9A-Za-z]", "", str(s["Section"])).upper()
        short = " ".join(str(s["section_desc"]).split())
        text = strip_title(full.get(num, ""), s["section_title"])  # the two copies word some titles differently
        source = "full text" if text and (not short or same_version(short, text)) else "main sentence only"
        used[source] += 1
        out.append({"section": num, "title": s["section_title"].strip(), "chapter": str(s["chapter"]),
                    "chapter_title": s["chapter_title"].strip(), "text": text if source == "full text" else short,
                    "source": source})
    print(f"IPC: {len(out)} sections, {sum(len(s['text'].split()) for s in out):,} words | {dict(used)} | "
          f"empty: {[s['section'] for s in out if not s['text']] or 'none'}", flush=True)
    return out


# ---------------------------------------------------------------- Supreme Court judgments
def all_judgments():
    """Every row of the dataset, a small batch at a time (the files are downloaded once, then cached)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    for n in range(len(requests.get(PARQUET, timeout=60).json())):
        path = hf_hub_download(JUDGMENTS, f"default/train/{n:04d}.parquet", repo_type="dataset",
                               revision="refs/convert/parquet")
        print(f"  file {n + 1} downloaded", flush=True)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=200, columns=KEEP + ["text_length", "is_short_order"]):
            yield from batch.to_pylist()


def scan():
    """One pass over all judgments: the landmark cases, and the criminal judgments to pick from
    (a full judgment, not a short order, of moderate length, that discusses the Penal Code)."""
    cands, found, total = [], {}, 0
    for r in all_judgments():
        total += 1
        n, year = r["text_length"] or 0, (r["judgment_dates"] or "")[-4:]
        pet, res = (r["pet"] or "").upper(), (r["res"] or "").upper()
        for i, (p, q, y) in enumerate(LANDMARKS):
            if str(y) == year and p in pet and q in res and 5000 < n < 400_000 and n > found.get(i, {"text_length": 0})["text_length"]:
                found[i] = r
        if ("crl" in (r["case_no"] or "").lower() and not r["is_short_order"] and 7000 < n < 30000
                and "penal code" in r["full_text"].lower()):
            cands.append(r)
    missing = [f"{p or '*'} v. {q or '*'} ({y})" for i, (p, q, y) in enumerate(LANDMARKS) if i not in found]
    print(f"Scanned {total:,} judgments: {len(cands):,} criminal candidates, {len(found)} of {len(LANDMARKS)} landmarks "
          f"found. Not in the dataset: {missing}", flush=True)
    return cands, [found[i] for i in sorted(found)]


def pick(cands, landmarks, budget):
    """Landmarks first, then round-robin over the sections so every section is covered before any
    gets its full quota. Within a section: the judgments that refer to it most, shorter ones first."""
    chosen, words = {}, 0

    def add(row, why):
        nonlocal words
        if row["csv_id"] in chosen:
            return False
        chosen[row["csv_id"]] = {**row, "picked_for": why}
        words += len(row["full_text"].split())
        return True

    for row in landmarks:
        if words < LANDMARK_WORDS:
            add(row, "landmark")
    refs = [Counter(m.group(1) + (m.group(2) or "") for m in REF.finditer(r["full_text"])) for r in cands]
    ranked = {sec: iter(sorted((i for i in range(len(cands)) if refs[i][sec] >= 3),
                               key=lambda i: (-min(refs[i][sec], 25), len(cands[i]["full_text"]))))
              for sec, _ in SECTIONS}
    got = Counter()
    for rnd in range(max(q for _, q in SECTIONS)):
        for sec, quota in SECTIONS:
            if rnd < quota and words < budget:
                for i in ranked[sec]:
                    if add(cands[i], f"Section {sec}"):
                        got[sec] += 1
                        break
    print(f"Picked per section: {dict(got)}", flush=True)
    return list(chosen.values()), words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=1_500_000, help="total words of judgments to keep")
    a = ap.parse_args()
    t0 = time.time()
    C.RAW_IPC.parent.mkdir(parents=True, exist_ok=True)

    with open(C.RAW_IPC, "w", encoding="utf-8") as f:
        json.dump(fetch_ipc(), f, ensure_ascii=False, indent=1)
    print("Supreme Court judgments (581 MB on the first run) ...", flush=True)
    rows, words = pick(*scan(), a.words)
    with open(C.RAW_JUDGMENTS, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["csv_id"], "pet": r["pet"], "res": r["res"], "case_no": r["case_no"],
                                "date": r["judgment_dates"], "outcome": r["outcome"], "bench": r["bench"],
                                "picked_for": r["picked_for"], "text": r["full_text"]}, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} judgments ({words:,} words, {sum(r['picked_for'] == 'landmark' for r in rows)} landmarks) "
          f"-> {C.RAW_JUDGMENTS}  [{(time.time() - t0) / 60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
