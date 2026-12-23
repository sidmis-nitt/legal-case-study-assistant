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

        turn = {"question": question, "queries": queries, "passages": numbers, "answer": None, "note": note}
        self.turns.append(turn)
        return turn

    def user_message(self, turn):
        # the facts go once, with the first question Claude answers; after that they are in the history
        head = f"Case facts:\n{self.facts}\n\n" if not self.messages else ""
        blocks = []
        for n in turn["passages"]:
            p = self.passages[n - 1]
            label = f"relevance {p['score']:.2f}" + (", below the relevance threshold" if p["below_threshold"] else "")
            blocks.append(f"[P{n}] {p['source']} ({label})\n{p['text']}")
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

    def to_markdown(self):
        out = ["# Case study", "", "## Facts", "", self.facts, ""]
        for i, t in enumerate(self.turns, 1):
            cited = {int(n) for n in re.findall(r"\bP(\d+)\b", t["answer"] or "")}
            out += [f"## Turn {i}", "", f"**Question:** {t['question']}", ""]
            if t["answer"]:
                out += [t["answer"], ""]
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
