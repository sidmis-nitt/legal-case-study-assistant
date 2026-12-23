"""Legal-aware text processing: cleaning, opinion labelling, chunking and
extraction of the 'major details' a lawyer scans for (holdings, issues,
dispositions, legal tests, statutes, cited authorities)."""
import html
import re

# ---------------------------------------------------------------- cleaning
_STAR_PAGE = re.compile(r"\[?\*\d{1,5}\]?")          # *123 / [*123] reporter page markers
_WS = re.compile(r"[ \t\u00a0]+")


def clean(text: str) -> str:
    text = html.unescape(text)  # the source data carries &amp; and &#167; (the section sign)
    text = text.encode("utf-8", "replace").decode("utf-8", "replace")  # drop bad surrogates
    text = text.replace("\ufffd", "").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = _STAR_PAGE.sub("", text)
    text = _WS.sub(" ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------- opinions
OPINION_LABELS = {
    "010combined": "Opinion", "020lead": "Majority opinion", "025plurality": "Plurality opinion",
    "030concurrence": "Concurrence", "035concurrenceinpart": "Concurrence in part / dissent in part",
    "040dissent": "Dissent", "050addendum": "Addendum", "060remittitur": "Remittitur",
    "070rehearing": "On rehearing", "080onthemerits": "On the merits", "090onmotiontostrike": "On motion",
}
_SECTION_HEAD = re.compile(
    r"^\s*(?:Mr\.\s+)?(?:Chief\s+)?(?:Justice|Judge|Circuit Judge)?\s*[A-Z][A-Za-z'\-]+,?\s*"
    r"(?:Circuit Judge,|District Judge,|J\.,|C\.\s?J\.,)?\s*"
    r"(?P<kind>dissenting|concurring(?: in part and dissenting in part)?|concurring in the judgment)",
    re.I)


def select_opinions(case: dict):
    """Prefer separately-authored opinions (majority/dissent labelled); fall back to the
    single combined text. Yields (label, author, text)."""
    ops = [o for o in case.get("opinions") or [] if (o.get("opinion_text") or "").strip()]
    separate = [o for o in ops if o.get("type") != "010combined"]
    chosen = separate if separate and sum(len(o["opinion_text"]) for o in separate) > 1500 else ops
    for o in chosen:
        label = OPINION_LABELS.get(o.get("type"), "Opinion")
        if str(o.get("per_curiam")) == "True":
            label = "Per curiam opinion"
        author = o.get("author_str") if o.get("author_str") not in (None, "None") else ""
        yield label, author, clean(o["opinion_text"])


# ---------------------------------------------------------------- chunking
_SENT = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z(\"'\[])")
_ABBREV_END = re.compile(r"\b(?:v|U\.S|S\.Ct|Ct|Inc|Co|Corp|No|Nos|Stat|App|Supp|Fed|Cir|Mr|Ms|Dr|Jr|Sr|"
                         r"[A-Z]|e\.g|i\.e|cf|id|Id|art|Art|ch|cl|seq|al|ed|Ed|U\.S\.C|F|L)\.$")


def split_sentences(text: str):
    """Sentence splitter that does not break on 'v.', 'U.S.', 'F.2d', 'Id.' etc."""
    parts, buf = [], ""
    for piece in _SENT.split(text):
        buf = f"{buf} {piece}".strip() if buf else piece.strip()
        if not _ABBREV_END.search(buf):
            parts.append(buf)
            buf = ""
    if buf:
        parts.append(buf)
    return [p for p in parts if p]


def chunk_opinion(text: str, base_label: str, size: int, overlap: int):
    """Paragraph- and sentence-aware sliding window. Tracks sub-opinion headings inside
    combined texts (e.g. 'Judge X, dissenting') so each chunk knows whose voice it is."""
    label = base_label
    units = []  # (sentence, label)
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        m = _SECTION_HEAD.match(para) if len(para) < 250 else None
        if m and base_label == "Opinion":
            k = m.group("kind").lower()
            label = "Dissent" if k == "dissenting" else (
                "Concurrence in part / dissent in part" if "dissent" in k else "Concurrence")
        for s in split_sentences(para):
            units.append((s, label))

    chunks, cur, cur_words, cur_label = [], [], 0, None
    for sent, lab in units:
        if cur and (lab != cur_label or cur_words >= size):
            chunks.append((" ".join(cur), cur_label))
            # carry overlap only within the same opinion voice
            keep, w = [], 0
            if lab == cur_label:
                for s in reversed(cur):
                    if w >= overlap:
                        break
                    keep.insert(0, s)
                    w += len(s.split())
            cur, cur_words = keep, w
        cur.append(sent)
        cur_words += len(sent.split())
        cur_label = lab
    if cur and cur_words > 25:
        chunks.append((" ".join(cur), cur_label))
    return chunks


# ---------------------------------------------------------------- key details
CITATION = re.compile(
    r"\b\d{1,4}\s+(?:U\.\s?S\.|S\.\s?Ct\.|L\.\s?Ed\.(?:\s?2d)?|F\.\s?Supp\.(?:\s?[23]d)?|"
    r"F\.(?:\s?(?:2d|3d|4th))?|F\.\s?R\.\s?D\.|B\.\s?R\.)\s+\d{1,5}\b")
CASE_NAME = re.compile(r"\b(?:[A-Z][A-Za-z.'&\-]+\s){0,3}[A-Z][A-Za-z.'&\-]+ v\. (?:[A-Z][A-Za-z.'&\-]+\s?){1,4}")
STATUTE = re.compile(
    r"\b\d+\s+U\.\s?S\.\s?C\.(?:\s?A\.)?\s+§+\s*[\w\-.()]*[\w)]"
    r"|\b(?:Fed\.\s?R\.\s?(?:Civ|Crim|Evid|App)\.\s?P?\.?|Rule)\s+\d+(?:\([a-z0-9]+\))*"
    r"|\b(?:First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth|Eleventh|Twelfth|"
    r"Thirteenth|Fourteenth|Fifteenth|Nineteenth)\s+Amendment\b"
    r"|\b(?:Title\s+[IVX]+|Section\s+\d+[a-z]?)\s+of\s+the\s+[A-Z][\w\s]{3,40}?Act\b"
    r"|\b(?:Due Process|Equal Protection|Commerce|Supremacy|Takings|Establishment|Free Exercise|"
    r"Confrontation|Double Jeopardy|Ex Post Facto|Contracts) Clause\b")

CUES = {
    # First person, present tense only: "held that" also matches lower-court rulings the opinion
    # reverses and old rules it abandons, which must never be shown as this case's holding.
    "Holding": re.compile(
        r"\b(?:we (?:therefore |now |thus |also )?(?:hold|conclude|reaffirm|decline)|"
        r"we agree with|we reject|our holding|we are persuaded)\b", re.I),
    "Issue": re.compile(
        r"\b(?:question (?:presented|before us|is whether)|we granted certiorari|the issue (?:is|here|presented)|"
        r"(?:this|the) case (?:presents|requires us)|at issue)\b", re.I),
    "Rule / test": re.compile(
        r"\b(?:the (?:proper |correct |appropriate )?(?:test|standard|inquiry|framework) (?:is|for|requires)|"
        r"must (?:show|demonstrate|prove|establish|allege)|burden (?:of proof|is on|shifts)|"
        r"factors?(?: to be)? (?:considered|include)|elements? of)\b", re.I),
    "Disposition": re.compile(
        r"\b(?:(?:judgment|decision|order) (?:of the [\w\s]{3,30})?is (?:affirmed|reversed|vacated)|"
        r"(?:affirmed|reversed|vacated)(?:,|\s+and)\s+(?:the case is\s+)?remanded|it is so ordered|"
        r"we (?:affirm|reverse|vacate|remand))\b", re.I),
}


def _uniq(items, limit):
    seen, out = set(), []
    for it in items:
        k = re.sub(r"^(?:See also|See|Compare|Cf\.|But|In|Accord|E\.g\.,?)\s+", "", re.sub(r"\s+", " ", it).strip(" ,;"))
        if k and k.lower() not in seen:
            seen.add(k.lower())
            out.append(k)
        if len(out) >= limit:
            break
    return out


def extract_key_details(text: str) -> dict:
    sents = split_sentences(text)
    tagged = {}
    for name, rx in CUES.items():
        hits = [s for s in sents if rx.search(s)]
        if hits:
            tagged[name] = _uniq(hits, 2)
    return {
        "key_sentences": tagged,  # {"Holding": [...], "Issue": [...], ...}
        "citations": _uniq(CITATION.findall(text), 8),
        "cases_cited": _uniq(CASE_NAME.findall(text), 6),
        "statutes": _uniq(STATUTE.findall(text), 8),
    }
