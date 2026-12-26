"""One case-study session: the facts, each question with the passages found for it, and Claude's answers.

Each turn: plan searches (Claude, or the question itself), run them on the local engine, number the passages
P1, P2, ... once per session, then stream an answer grounded in this turn's passages (app.py does the streaming).
"""
import re

import config as C
import llm  # called as llm.plan_searches / llm.stream_answer so tests can swap them

ANALYSE = ("Analyse this case: which IPC offences may apply and why, the ingredients of each and how the facts "
           "meet or miss them, possible defences or exceptions, relevant Supreme Court judgments, and what facts "
           "or evidence to find out next.")
TYPES = {"statute": "IPC section", "judgment": "Supreme Court judgment", "user": "your document - not legal authority"}


def cited_numbers(answer):
    """Passage numbers an answer cites: every P-number inside a [...] or (...) group, other words ignored:
    [P3], [P 3], (P3), [P3, P5], [P3 and P5], [P3; see P99], [P3, para 12], ranges [P3-P5], [P3-5], [P3–P5],
    [P3—P5], [P3 to P5]. A bare P3, "(page 3)", "(3)" or "(State of UP 1990)" is no citation."""
    cited = set()
    for group in re.findall(r"[\[(]([^\[\]()]*)[\])]", answer or ""):
        for a, b in re.findall(r"\bP\s*(\d+)(?:\s*(?:[-–—]|\bto\b)\s*(?:P\s*)?(\d+))?", group):
            a, b = int(a), int(b or a)
            # shortcut: a range is expanded only up to 50 numbers, so "[P1-P99999]" cannot hang the app
            cited.update(range(a, b + 1) if 0 <= b - a <= 50 else {a, b})
    return cited


class CaseStudy:
    def __init__(self, facts):
        """Blank facts raise ValueError: there is nothing to study or search for."""
        self.facts = (facts or "").strip()
        if not self.facts:
            raise ValueError("Type the facts of the case first.")
        self.passages, self.turns, self.messages = [], [], []
        self._numbers = {}  # (source, text) -> n, so the same passage keeps its number across turns

    def prepare(self, rag, question, client=None):
        """Plan and run the searches for one question; append the turn and return it. Blank question: ValueError."""
        question = (question or "").strip()
        if not question:
            raise ValueError("Type a question first.")
        # the analysis question matches nothing in the index; the facts themselves are the better query
        fallback = [" ".join(self.facts.split()[:60]) if question == ANALYSE else question]
        queries, note = fallback, "Claude is off, so no answer was written: read the passages below."
        if client is not None:
            note = None
            recent = [(t["question"], t["answer"]) for t in self.turns if t["answer"]][-3:]
            try:
                queries = llm.plan_searches(client, self.facts, recent, question)
            except llm.ClaudeError as e:
                note = f"Search planning failed ({e}); searched for the question itself instead."

        found = {}  # (source, text) -> best item over this turn's queries
        for q in queries:
            res = rag.search(q)
            for item, below in [(r, False) for r in res["results"]] + [(r, True) for r in res["closest"]]:
                key = (item["source"], item["text"])
                if key not in found or item["score"] > found[key]["score"]:
                    found[key] = {**item, "below_threshold": below}

        numbers = []
        for key, item in sorted(found.items(), key=lambda kv: -kv[1]["score"])[:C.STUDY_PASSAGES]:
            if key in self._numbers:  # seen before: same number, this turn's score
                n = self._numbers[key]
                self.passages[n - 1].update(score=item["score"], below_threshold=item["below_threshold"])
            else:
                n = self._numbers[key] = len(self.passages) + 1
                self.passages.append({"n": n, **item})
            numbers.append(n)

        turn = {"question": question, "queries": queries, "passages": numbers, "answer": None, "note": note,
                "citation_check": None}
        self.turns.append(turn)
        return turn

    def user_message(self, turn):
        # the facts go once, with the first question Claude answers; after that they are in the history
        head = f"Case facts:\n{self.facts}\n\n" if not self.messages else ""
        blocks = []
        for n in turn["passages"]:
            p = self.passages[n - 1]
            label = f"relevance {p['score']:.2f}" + (", below the relevance threshold" if p["below_threshold"] else "")
            # text can neither close the fence nor open a fake one (any case, any spacing): "<" becomes "&lt;"
            inner = re.sub(r"<(\s*/?\s*passage)", r"&lt;\1", f"{p['source']} ({label})\n{p['text']}", flags=re.I)
            blocks.append(f'<passage id="P{n}" type="{TYPES.get(p.get("kind"), "unknown")}">\n{inner}\n</passage>')
        body = "\n\n".join(blocks) if blocks else "(No passages were found for this question.)"
        return f"{head}{body}\n\nQuestion: {turn['question']}"

    def answer(self, turn, client):
        """Stream Claude's answer; turn["answer"] is set only once the whole answer arrived."""
        chunks = []
        try:
            for text in llm.stream_answer(client, self.messages, self.user_message(turn)):
                chunks.append(text)
                yield text
        except llm.ClaudeError as e:
            turn["note"] = str(e)
            raise
        turn["answer"] = "".join(chunks)
        turn["citation_check"] = self._check_citations(turn)

    def _check_citations(self, turn):
        """None if every [Pn] the answer cites was given to Claude (this turn or an earlier answered one), else a message."""
        cited = cited_numbers(turn["answer"])
        if not cited:
            return "This answer cites no passages." if turn["passages"] else None
        given = {n for t in self.turns if t is turn or t["answer"] is not None for n in t["passages"]}
        unknown = sorted(cited - given)
        if not unknown:
            return None
        names = ", ".join(f"P{n}" for n in unknown)
        return f"Cites {names}, which {'was' if len(unknown) == 1 else 'were'} not among the passages Claude was given."

    def to_markdown(self):
        out = ["# Case study", "", "## Facts", "", self.facts, ""]
        for i, t in enumerate(self.turns, 1):
            cited = cited_numbers(t["answer"])
            out += [f"## Turn {i}", "", f"**Question:** {t['question']}", ""]
            if t["answer"]:
                out += [t["answer"], ""]
            if t.get("citation_check"):
                out += [f"_Citation check: {t['citation_check']}_", ""]
            if t["note"]:
                out += [f"_{t['note']}_", ""]
            out += ["Searched for: " + "; ".join(t["queries"]), "",
                    "Passages: " + (", ".join(f"P{n}" + (" (cited)" if n in cited else "") for n in t["passages"])
                                    or "none found"), ""]
        if self.passages:
            out += ["## Passages", ""]
            for p in self.passages:
                below = ", below the relevance threshold" if p["below_threshold"] else ""
                out += [f"### P{p['n']}. {p['source']}", "", f"Relevance {p['score']:.2f}{below}", "",
                        "> " + p["text"].replace("\n", "\n> "), ""]
        return "\n".join(out)
