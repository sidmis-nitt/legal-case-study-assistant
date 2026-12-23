"""Text processing for Indian criminal law: cleaning, sentence splitting, chunking and
extraction of the 'major details' a lawyer scans for (punishment, holdings, issues,
legal tests, outcomes, sections, citations, cited cases)."""
import html
import re

# ---------------------------------------------------------------- cleaning
# Page furniture only. Case-sensitive on purpose: "at page 715" in a citation must survive.
_FURNITURE = re.compile(
    r"https?://JUDIS\.NIC\.IN\s+SUPREME COURT OF INDIA\s+Page\s+\d+\s+of\s+\d+"   # page header of older judgments
    r"|Signature Not Verified.{0,200}?Reason:"                                    # e-signature stamp on newer ones
    r"|\bPage\s+\d+\s+of\s+\d+\b|\bPage\s+\d+\b", re.S)


def clean(text: str) -> str:
    text = html.unescape(text)
    text = text.encode("utf-8", "replace").decode("utf-8", "replace")  # drop bad surrogates
    for a, b in (("\ufffd", ""), ("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"')):
        text = text.replace(a, b)
    return " ".join(_FURNITURE.sub(" ", text).split())


# ---------------------------------------------------------------- keyword search
STOP = set("""a an the of to in and or for on by with at from as is was were be been are that this
which it its their his her he she they we our not no but if than then so such any all these those
there here into upon also may shall would could should has have had do does did""".split())


def tokenize(text):
    return [t for t in re.findall(r"§|[a-z0-9]+(?:\.[a-z0-9]+)*", text.lower()) if t not in STOP]


# ---------------------------------------------------------------- sentences
# A closing quote or bracket stays with its sentence (it is looked back at, never consumed).
_SENT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[A-Z(\"'\[\d])")
_ABBREV_END = re.compile(
    r"\b(?:v|vs|Vs|VS|No|Nos|Sec|Secs|Ss|Art|Arts|Cl|cl|Cri|Crl|Cr|Hon|Mr|Mrs|Ms|Dr|Smt|Sh|Shri|Sri|Mohd|Md|Ltd|Pvt|"
    r"Co|Corp|Govt|Rs|Ex|Exh|Ext|Exts|Supp|Vol|vol|Edn|Anr|Ors|anr|ors|viz|cf|para|paras|pp|Addl|Distt|"
    r"i\.e|e\.g|w\.e\.f|r/w|u/s|[A-Za-z])\.$")
_PARA_NO = re.compile(r"\(?\d{1,3}[.)]")  # "12." alone is a paragraph number: it belongs to what follows


def split_sentences(text: str):
    """Sentence splitter that does not break on 'v.', 'P.W. 3', 'Rs. 500', 'State of U.P.' or '12.'"""
    parts, buf = [], ""
    for piece in _SENT.split(text):
        buf = f"{buf} {piece}" if buf else piece
        if not (_ABBREV_END.search(buf) or _PARA_NO.fullmatch(buf)):
            parts.append(buf)
            buf = ""
    if buf:
        parts.append(buf)
    return parts


# ---------------------------------------------------------------- chunking
def chunk_text(text: str, size: int, overlap: int):
    """Sentence-aware windows of at most about `size` words. Neighbours share whole sentences worth
    up to `overlap` words."""
    units = []
    for s in split_sentences(text):
        w = s.split()
        # a sentence longer than a chunk is cut up first, so it can never be carried over whole as "overlap"
        units += [" ".join(w[i:i + size]) for i in range(0, len(w), size)] if len(w) > size else [s]
    chunks, cur, n, carried = [], [], 0, 0
    for u in units:
        k = len(u.split())
        if cur and n + k > size:
            chunks.append(" ".join(cur))
            keep, n = [], 0
            for s in reversed(cur):
                if n + len(s.split()) > overlap:
                    break
                keep.insert(0, s)
                n += len(s.split())
            cur, carried = keep, len(keep)
        cur.append(u)
        n += k
    fresh = " ".join(cur[carried:])
    if chunks and len(fresh.split()) < 15:  # a tiny tail (often the outcome) joins the previous chunk
        chunks[-1] = f"{chunks[-1]} {fresh}".strip()
    elif cur:
        chunks.append(" ".join(cur))
    return chunks


# ---------------------------------------------------------------- key details
_ACT = r"(?:I\.?\s?P\.?\s?C\.?|(?:Indian )?Penal Code|Cr\.?\s?P\.?\s?C\.?|Code of Criminal Procedure|Evidence Act|Constitution)"
_NUM = r"\d{1,3}(?:\s?-?\s?[A-Z]{1,2}\b)?(?:\s?\(\d+\))?"
SECTION = re.compile(
    rf"\b(?:[Ss]ections?|[Ss]ecs?\.|u/s\.?|[Ss]s?\.)\s?{_NUM}"
    rf"(?:\s?(?:,|/|and|or|read with|r/w)\s?(?:[Ss]ections?\s)?\d{{2,3}}(?:\s?-?\s?[A-Z]{{1,2}}\b)?)*"
    rf"(?:,?\s(?:of\s(?:the\s)?)?{_ACT})?"
    rf"|\bArticles?\s\d{{1,3}}[A-Z]?(?:\(\d+\))?(?:\s(?:and|,)\s\d{{1,3}}[A-Z]?)*(?:\sof\sthe\sConstitution)?")
CITATION = re.compile(
    r"\bAIR\s\d{4}\s(?:SC|Supreme Court)\s\d+"
    r"|\(\d{4}\)\s?\d{0,2}\s?(?:Supp\.?\s?(?:\(\d+\)\s?)?)?S\.?C\.?[CR]\.?\s?(?:\((?:Cri|Crl|L&S)\.?\)\s?)?\d+"
    r"|\b\d{4}\s?(?:\(\d+\)|Supp\.?\s?(?:\(\d+\))?)\s?S\.?C\.?[CR]\.?\s?(?:\((?:Cri|Crl)\.?\)\s?)?\d+"
    r"|\[\d{4}\]\s?(?:Supp\.?\s?)?\d{0,2}\s?S\.?C\.?R\.?\s?\d+"
    r"|\b\d{4}\s?Cri\.?\s?L\.?\s?J\.?\s?\d+|\b\d{4}\sINSC\s\d+|\bJT\s\d{4}\s?\(\d+\)\sSC\s\d+")
_LEAD = (r"In|See|Vide|Also|But|As|Thus|And|Then|Later|Recently|Similarly|Following|Relying|Reliance|Per|Compare|Cf|"
         r"Whereas|While|Though|However|Therefore|Hence|Since|Unlike|Like|From|After|Before|Both|Reference|Referring")
_PARTY = r"(?:[A-Z][\w.'&/\-]*|of|the|and|for|alias|@|through)"
CASE_NAME = re.compile(rf"\b(?!(?:{_LEAD})\b)[A-Z][\w.'&/\-]*(?:\s{_PARTY}){{0,6}}?\s[Vv](?:s|ersus)?\.?\s"
                       rf"[A-Z][\w.'&/\-]*(?:\s{_PARTY}){{0,6}}")
_TRAIL = re.compile(r"(?:[\s,;]+(?:of|the|and|for|alias|@|through))*[\s,;]*$")

STATUTE_CUES = {
    "Punishment": re.compile(r"\b(?:shall be punished with|punishable with|shall (?:also )?be liable to fine)\b", re.I),
    # "by lawful means" is not a definition: "means" only counts after 'the word/expression ...'
    "Definition": re.compile(r"\b(?:is said to|(?:are|is) (?:called|designated)|denotes?)\b"
                             r"|\b(?:words?|expressions?|terms?)\b[^.]{0,80}\b(?:means?|includes?)\b", re.I),
}
# First person only: "held that" also matches a lower court's ruling that the judgment goes on to reverse.
JUDGMENT_CUES = {
    "Holding": re.compile(
        r"\b(?:we (?:therefore |accordingly |thus |also |now )?(?:hold|conclude|find|reject|agree with)|"
        r"we are (?:of the (?:considered |firm |clear )?(?:view|opinion)|unable to (?:agree|accept)|satisfied)|"
        r"in our (?:considered |firm )?(?:view|opinion|judgment)|we have no hesitation)\b", re.I),
    "Issue": re.compile(
        r"\b(?:(?:question|point)s? (?:that |which )?(?:arises?|falls?|is|are) for (?:our )?(?:consideration|determination|decision)|"
        r"(?:short|only|main|core|sole|moot) (?:question|point|issue)|points? for (?:consideration|determination)|"
        r"the (?:question|issue) (?:is|was|before us|that arises))\b", re.I),
    "Rule / test": re.compile(
        r"\b(?:it is (?:well[- ])?settled|settled (?:law|principle|position)|(?:essential |necessary )?ingredients (?:of|to)|"
        r"in order to (?:attract|constitute|bring home|establish)|must (?:prove|establish|show)|"
        r"burden (?:of proof|lies|is on|shifts)|the test (?:is|laid down))\b", re.I),
    "Outcome": re.compile(
        r"\b(?:appeals? (?:is|are|stands?|must be|deserves? to be|fails? and is) (?:accordingly |hereby |therefore |partly )?"
        r"(?:allowed|dismissed|disposed)|(?:conviction|sentence|judgment|order)[\w\s,]{0,60}? (?:is|are) (?:hereby |accordingly )?"
        r"(?:set aside|upheld|confirmed|maintained|affirmed|restored|modified|altered|reduced|commuted)|"
        r"(?:is|are|stands?) acquitted|we (?:allow|dismiss|set aside|uphold|acquit|confirm))\b", re.I),
}


# what counsel asked for is not what the court decided
_ARGUMENT = re.compile(r"\b(?:submitted|submits|submission|contended|contends|contention|urged|argued|prayed)\b", re.I)


def _uniq(items, limit):
    seen, out = set(), []
    for it in items:
        k = " ".join(it.split()).strip(" ,;")
        if k and k.lower() not in seen:
            seen.add(k.lower())
            out.append(k)
        if len(out) >= limit:
            break
    return out


def extract_key_details(text: str, statute: bool = False) -> dict:
    """statute=True for a section of the Code (punishment, definition); otherwise a judgment."""
    sents = split_sentences(text)
    tagged = {}
    for name, rx in (STATUTE_CUES if statute else JUDGMENT_CUES).items():
        hits = [s for s in sents if rx.search(s) and not (name in ("Holding", "Outcome") and _ARGUMENT.search(s))]
        if hits:
            tagged[name] = _uniq(hits, 2)
    return {
        "key_sentences": tagged,  # {"Holding": [...], "Outcome": [...], ...}
        # drop a sentence-ending full stop ("of the IPC."), keep the one in "I.P.C."
        "sections": _uniq((m[:-1] if m.endswith(".") and "." not in m[-4:-1] else m for m in SECTION.findall(text)), 8),
        "citations": _uniq(CITATION.findall(text), 8),
        "cases_cited": _uniq((_TRAIL.sub("", m) for m in CASE_NAME.findall(text)), 6),
    }
