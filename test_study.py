"""Self-check for the case-study session (no models, no API calls):  .venv\\Scripts\\python test_study.py

Blank facts (CaseStudy) or a blank question (prepare) raise ValueError with a message fit to show, and add no turn.
"""
import config as C
import llm
import study
from study import ANALYSE, CaseStudy


def item(name, score, text=None):
    """One rag.search "results"/"closest" item, with the keys rag.py _pack returns."""
    return {"score": score, "kind": "judgment", "case_name": name, "citation": "(2001) 1 SCC 1", "court": "Supreme Court",
            "date": "2001-01-01", "outcome": "", "note": "", "source": f"{name} · Supreme Court · 2001",
            "text": text or f"Text of {name}.", "key_passages": [], "key_sentences": {}, "sections": ["302"],
            "citations": [], "cases_cited": []}


class FakeRag:
    def __init__(self, answers):
        self.answers, self.calls = answers, []  # query -> (results, closest)

    def search(self, query):
        self.calls.append(query)
        results, closest = self.answers.get(query, ([], []))
        return {"query": query, "threshold": C.THRESHOLD, "focus": [], "added_terms": [], "results": results,
                "closest": closest, "digest": {}}


def no_call(*a, **k):
    raise AssertionError("Claude must not be called without a client")


def fake_stream(chunks, fail=None):
    def stream_answer(client, history, user_content):
        yield from chunks
        if fail:
            raise llm.ClaudeError(fail)
        history += [{"role": "user", "content": user_content}, {"role": "assistant", "content": "".join(chunks)}]
    return stream_answer


FACTS = " ".join(f"w{i}" for i in range(80)) + " The accused struck the victim."

# blank input
for bad in ("", "   \n", None):
    try:
        CaseStudy(bad)
        raise AssertionError("blank facts accepted")
    except ValueError as e:
        assert "facts" in str(e)
case = CaseStudy("  " + FACTS + "  ")
assert case.facts == FACTS
try:
    case.prepare(FakeRag({}), "  ")
    raise AssertionError("blank question accepted")
except ValueError:
    assert case.turns == []

# without Claude: analysis searches the first 60 words of the facts; a note says why there is no answer
study.llm.plan_searches = study.llm.stream_answer = no_call
first60 = " ".join(FACTS.split()[:60])
a, b, c = item("A", 0.95), item("B", 0.85), item("C", 0.30)
rag = FakeRag({first60: ([b, a], [c])})
t1 = case.prepare(rag, ANALYSE)
assert rag.calls == [first60] and t1["queries"] == [first60]
assert t1["passages"] == [1, 2, 3] and [case.passages[n - 1]["case_name"] for n in t1["passages"]] == ["A", "B", "C"]
assert [p["n"] for p in case.passages] == [1, 2, 3]
assert [p["below_threshold"] for p in case.passages] == [False, False, True]
assert case.passages[0]["key_sentences"] == {} and case.passages[0]["sections"] == ["302"]  # the whole item is kept
assert t1["answer"] is None and "Claude is off" in t1["note"]
assert case.turns == [t1]

# a follow-up without Claude searches the question itself; a passage seen before keeps its number
d = item("D", 0.99)
same_source_other_text = item("A", 0.90, text="Another part of A.")
rag = FakeRag({"what about intent?": ([d, item("A", 0.97)], [same_source_other_text])})
t2 = case.prepare(rag, "what about intent?")
assert rag.calls == ["what about intent?"]
assert t2["passages"] == [4, 1, 5], t2["passages"]
assert case.passages[0]["score"] == 0.97 and len(case.passages) == 5  # latest score, no duplicate entry

# user_message: facts while no Claude turn succeeded, then the passages, then the question
msg = case.user_message(t1)
assert msg.startswith(f"Case facts:\n{FACTS}\n\n") and msg.endswith(f"Question: {ANALYSE}")
assert "[P3] C · Supreme Court · 2001 (relevance 0.30, below the relevance threshold)\nText of C." in msg
assert "[P1] A · Supreme Court · 2001 (relevance 0.97)\nText of A." in msg

# answer: success sets the answer and grows the history; afterwards the facts are not re-sent
study.llm.stream_answer = fake_stream(["Murder [P1]", " needs intent."])
assert "".join(case.answer(t1, client="fake")) == "Murder [P1] needs intent."
assert t1["answer"] == "Murder [P1] needs intent." and len(case.messages) == 2
assert case.messages[0]["content"].startswith("Case facts:")
assert not case.user_message(t2).startswith("Case facts:")

# answer: a ClaudeError mid-stream records a note, leaves no answer and is re-raised; history untouched
study.llm.stream_answer = fake_stream(["partial"], fail="Claude is rate-limited right now.")
got = []
try:
    for chunk in case.answer(t2, client="fake"):
        got.append(chunk)
    raise AssertionError("ClaudeError swallowed")
except llm.ClaudeError:
    pass
assert got == ["partial"] and t2["answer"] is None and t2["note"] == "Claude is rate-limited right now."
assert len(case.messages) == 2

# an answer abandoned mid-stream (e.g. the page reran) is not recorded
study.llm.stream_answer = fake_stream(["one", "two"])
gen = case.answer(t2, client="fake")
next(gen)
gen.close()
assert t2["answer"] is None

# with Claude: planned queries, last 3 answered turns as context, dedupe across queries, at most STUDY_PASSAGES
seen = {}
def plan(client, facts, recent, question):
    seen.update(client=client, facts=facts, recent=recent, question=question)
    return ["q1", "q2"]
study.llm.plan_searches = plan
many = [item(f"M{i}", round(0.50 + i / 100, 2)) for i in range(20)]
rag = FakeRag({"q1": (many[:12], [d]), "q2": (many[8:], [item("A", 0.20)])})  # D and A: known; M8-M11 in both
t3 = case.prepare(rag, "Which judgments?", client="fake")
assert seen == {"client": "fake", "facts": FACTS, "recent": [(ANALYSE, "Murder [P1] needs intent.")],
                "question": "Which judgments?"}
assert rag.calls == ["q1", "q2"] and t3["queries"] == ["q1", "q2"] and t3["note"] is None
assert len(t3["passages"]) == C.STUDY_PASSAGES == 12
assert t3["passages"][0] == 4  # D (0.99) first, keeps its number
kept = [case.passages[n - 1] for n in t3["passages"]]
assert [p["score"] for p in kept] == sorted((p["score"] for p in kept), reverse=True)
assert [p["case_name"] for p in kept[1:]] == [f"M{i}" for i in range(19, 8, -1)]
assert t3["passages"][1:] == list(range(6, 17)) and len(case.passages) == 16  # dropped passages take no number
assert case.passages[3]["below_threshold"] is True  # D came back only as "closest" this time

# recent = the last 3 answered turns only
for i in range(4):
    t = case.prepare(FakeRag({}), f"extra {i}", client="fake")
    t["answer"] = f"ans {i}"
case.prepare(FakeRag({}), "latest", client="fake")
assert seen["recent"] == [("extra 1", "ans 1"), ("extra 2", "ans 2"), ("extra 3", "ans 3")]
assert case.turns[-1]["passages"] == []
assert "(No passages were found for this question.)" in case.user_message(case.turns[-1])

# planning fails: the note says so and the question itself is searched
def broken_plan(*a):
    raise llm.ClaudeError("Could not reach Claude.")
study.llm.plan_searches = broken_plan
rag = FakeRag({"is it 304?": ([item("E", 0.91)], [])})
t4 = case.prepare(rag, "is it 304?", client="fake")
assert rag.calls == ["is it 304?"] and t4["queries"] == ["is it 304?"]
assert "Could not reach Claude." in t4["note"] and t4["passages"] == [17]
case2 = CaseStudy(FACTS)  # analysis turn falls back to the facts when planning fails
rag = FakeRag({})
case2.prepare(rag, ANALYSE, client="fake")
assert rag.calls == [first60]

# notes for download: facts, questions, answers, notes, searches, passage sources and text
md = case.to_markdown()
for part in (FACTS, ANALYSE, "Murder [P1] needs intent.", "what about intent?", "Claude is rate-limited right now.",
             "Searched for: q1; q2", "P1 (cited)", "### P3. C · Supreme Court · 2001", "Text of C.", "E · Supreme Court"):
    assert part in md, part
print("test_study: all checks passed")
