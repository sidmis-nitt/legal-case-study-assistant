"""Evals for "Study a case": the interactive case-study mode, answered by Claude through either the Claude API
(API key) or the local Claude Code login.

    .venv\\Scripts\\python evals\\run_evals.py              (no real Claude calls)
    set EVAL_LIVE=1 first to add one real Claude Code call (uses your Claude Code plan limits)

Drives the real Streamlit app headlessly (streamlit.testing.v1.AppTest) with the real retrieval engine. The API
path uses the real anthropic SDK against a local fake Claude server (ANTHROPIC_BASE_URL); the Claude Code path
uses a fake claude executable (CLAUDE_CLI). Exit code 0 = every check passed.

Groups: correctness (Claude answers grounded in found passages, conversation memory, notes), edge cases (no
credentials, API errors, refusals, blank input), end to end (a whole study session, then a new case).
"""
import json
import os
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

FACTS = ("On 12 March 2023, during a quarrel over a land boundary, Ramesh picked up an iron rod and struck his "
         "neighbour Suresh on the head. Suresh died in hospital two days later. Ramesh says Suresh attacked him "
         "first with a stick.")
PLANNED = ["culpable homicide not amounting to murder sudden fight", "right of private defence of the body"]

# ------------------------------------------------------------------ fake Claude server
STATE = {"mode": "ok", "answers": [], "requests": []}


def _message(text, stop="end_turn"):
    content = [{"type": "text", "text": text}] if text else []
    return {"id": "msg_eval", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": content,
            "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 50, "output_tokens": 20}}


def _sse(text, stop):
    msg = _message("", None)
    ev = [{"type": "message_start", "message": msg}]
    if text:
        ev += [{"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
               {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text[:10]}},
               {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text[10:]}},
               {"type": "content_block_stop", "index": 0}]
    ev += [{"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {"output_tokens": 20}}, {"type": "message_stop"}]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in ev).encode()


class FakeClaude(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        STATE["requests"].append({"path": self.path, "headers": dict(self.headers), "body": body})
        if STATE["mode"] == "error500":
            return self._send(500, "application/json", json.dumps(
                {"type": "error", "error": {"type": "api_error", "message": "eval: server error"}}).encode())
        planning = "format" in (body.get("output_config") or {})
        if planning:
            text, stop = json.dumps({"queries": PLANNED}), "end_turn"
        elif STATE["mode"] == "refusal":
            text, stop = "", "refusal"
        else:
            text, stop = (STATE["answers"].pop(0) if STATE["answers"] else "Generic answer [P1]."), "end_turn"
        if body.get("stream"):
            self._send(200, "text/event-stream", _sse(text, stop))
        else:
            self._send(200, "application/json", json.dumps(_message(text, stop)).encode())

    def _send(self, code, ctype, data):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


server = ThreadingHTTPServer(("127.0.0.1", 0), FakeClaude)
threading.Thread(target=server.serve_forever, daemon=True).start()
CLAUDE_ENV = {"ANTHROPIC_API_KEY": "sk-eval-dummy", "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{server.server_port}",
              "ANTHROPIC_MAX_RETRIES": "0"}


def claude_on(on, cli=""):
    """on: API credentials pointing at the fake server. cli: path of a Claude Code executable ("" = none)."""
    for k in [k for k in os.environ if k.startswith("ANTHROPIC")]:
        del os.environ[k]
    os.environ["CLAUDE_CLI"] = cli  # "" hides the real Claude Code install on this machine
    if on:
        os.environ.update(CLAUDE_ENV)


# A fake Claude Code executable: a .bat running a Python script that logs argv + stdin and prints stream-json
# in the shape the real CLI prints (checked against claude 2.1.185).
import tempfile  # noqa: E402

FAKE_DIR = Path(tempfile.mkdtemp(prefix="fake_claude_"))
FAKE_LOG = FAKE_DIR / "calls.jsonl"
(FAKE_DIR / "fake.py").write_text(r'''
import json, sys
argv, stdin = sys.argv[1:], sys.stdin.read()
log, answers = sys.argv[0].replace("fake.py", "calls.jsonl"), sys.argv[0].replace("fake.py", "answers.json")
with open(log, "a", encoding="utf-8") as f:
    f.write(json.dumps({"argv": argv, "stdin": stdin}) + "\n")
out = lambda o: print(json.dumps(o), flush=True)
out({"type": "system", "subtype": "init", "tools": [], "model": "claude-fake"})
if "--json-schema" in argv:
    out({"type": "result", "subtype": "success", "is_error": False, "result": "", "stop_reason": "end_turn",
         "structured_output": {"queries": ["culpable homicide sudden fight", "right of private defence"]}})
else:
    q = json.load(open(answers, encoding="utf-8"))
    text = q.pop(0) if q else "CLI generic answer [P1]."
    json.dump(q, open(answers, "w", encoding="utf-8"))
    for part in (text[:8], text[8:]):
        out({"type": "stream_event", "event": {"type": "content_block_delta", "index": 0,
             "delta": {"type": "text_delta", "text": part}}})
    out({"type": "result", "subtype": "success", "is_error": False, "result": text, "stop_reason": "end_turn"})
''', encoding="utf-8")
FAKE_CLI = FAKE_DIR / "claude.bat"
FAKE_CLI.write_text(f'@"{sys.executable}" "{FAKE_DIR / "fake.py"}" %*\n', encoding="utf-8")


def cli_answers(*texts):
    (FAKE_DIR / "answers.json").write_text(json.dumps(list(texts)), encoding="utf-8")
    FAKE_LOG.unlink(missing_ok=True)


def cli_calls():
    return [json.loads(l) for l in FAKE_LOG.read_text(encoding="utf-8").splitlines()] if FAKE_LOG.exists() else []


def answer_requests():
    return [r["body"] for r in STATE["requests"] if "format" not in (r["body"].get("output_config") or {})]


# ------------------------------------------------------------------ app helpers
from streamlit.testing.v1 import AppTest  # noqa: E402


def new_app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def texts(at):
    out = []
    for kind in ("markdown", "caption", "info", "warning", "error", "success", "subheader"):
        out += [str(e.value) for e in getattr(at, kind)]
    return out + [e.label for e in at.expander]


def seen(at, s):
    return any(s in t for t in texts(at))


def button(at, label):
    return next(b for b in at.button if b.label == label)


def start_case(at, facts=FACTS):
    at.text_area[0].input(facts)
    button(at, "Analyse this case").click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def ask(at, q):
    at.chat_input[0].set_value(q).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


# ------------------------------------------------------------------ checks
CHECKS = []


def check(group):
    def deco(fn):
        CHECKS.append((group, fn))
        return fn
    return deco


@check("correctness")
def claude_answer_is_grounded_in_found_passages():
    claude_on(True)
    STATE.update(mode="ok", requests=[], answers=["ANSWER-ONE: consider Section 304 [P1]."])
    at = new_app()
    assert at.toggle[0].value, "Claude toggle should be on when credentials exist"
    assert seen(at, "Anthropic"), "users must be told what is sent to Anthropic"
    start_case(at)
    assert seen(at, "ANSWER-ONE"), "Claude's answer is not shown"
    case = at.session_state["case"]
    turn = case.turns[-1]
    assert turn["answer"] and "ANSWER-ONE" in turn["answer"]
    assert turn["passages"], "no passages were found for the case"
    assert all(q in turn["queries"] for q in PLANNED), f"planned searches not used: {turn['queries']}"
    assert any(f"P{turn['passages'][0]}" in lbl for lbl in [e.label for e in at.expander]), "passages not shown"
    body = answer_requests()[-1]
    sent = json.dumps(body["messages"], ensure_ascii=False)
    assert body["model"] == "claude-opus-5-5"
    assert not {"temperature", "top_p", "top_k"} & set(body), "sampling params are rejected by the API"
    assert FACTS in sent, "the case facts were not sent to Claude"
    first = case.passages[turn["passages"][0] - 1]
    assert first["text"][:200] in sent, "the found passage text was not sent to Claude"
    assert f"P{first['n']}" in sent, "passages are not labelled for citation"
    assert body.get("system"), "no instructions were given to Claude"


@check("correctness")
def follow_up_remembers_the_conversation():
    claude_on(True)
    STATE.update(mode="ok", requests=[], answers=["ANSWER-ONE [P1].", "ANSWER-TWO: private defence [P2]."])
    at = start_case(new_app())
    ask(at, "Can Ramesh claim the right of private defence?")
    assert seen(at, "ANSWER-TWO") and seen(at, "ANSWER-ONE"), "both answers should stay on screen"
    body = answer_requests()[-1]
    sent = json.dumps(body["messages"], ensure_ascii=False)
    assert "ANSWER-ONE" in sent, "the earlier answer was not sent back, so follow-ups lose context"
    assert "Can Ramesh claim the right of private defence?" in sent
    assert sent.count(FACTS) == 1, "the facts should be sent once, not repeated every turn"
    case = at.session_state["case"]
    assert len(case.turns) == 2
    assert [p["n"] for p in case.passages] == list(range(1, len(case.passages) + 1)), "passage numbers not stable"


@check("correctness")
def study_notes_capture_the_session():
    claude_on(True)
    STATE.update(mode="ok", requests=[], answers=["ANSWER-ONE [P1].", "ANSWER-TWO [P2]."])
    at = ask(start_case(new_app()), "What is the punishment if it is culpable homicide?")
    assert at.get("download_button"), "no way to keep study notes"
    notes = at.session_state["case"].to_markdown()
    for s in (FACTS, "What is the punishment if it is culpable homicide?", "ANSWER-ONE", "ANSWER-TWO"):
        assert s in notes, f"notes are missing: {s[:40]}"
    first = at.session_state["case"].passages[0]
    assert first["source"] in notes, "notes do not say where passages come from"


@check("edge")
def works_without_claude_credentials():
    claude_on(False)
    STATE.update(mode="ok", requests=[])
    at = new_app()
    assert not at.toggle[0].value, "toggle must be off without credentials"
    start_case(at)
    turn = at.session_state["case"].turns[-1]
    assert turn["passages"] and turn["answer"] is None and turn["note"], "should show passages and say Claude is off"
    assert not STATE["requests"], "no request may be made without credentials"
    ask(at, "What is the punishment for murder?")
    assert len(at.session_state["case"].turns) == 2


@check("edge")
def api_error_keeps_the_session_usable():
    claude_on(True)
    STATE.update(mode="ok", requests=[], answers=["ANSWER-ONE [P1]."])
    at = start_case(new_app())
    STATE["mode"] = "error500"
    ask(at, "Was there a sudden fight?")
    case = at.session_state["case"]
    assert case.turns[-1]["passages"], "passages should still be shown when Claude fails"
    assert case.turns[-1]["answer"] is None and case.turns[-1]["note"], "the failure must be explained"
    assert at.warning or at.error, "no visible message about the failure"
    STATE.update(mode="ok", answers=["ANSWER-THREE [P1]."])
    ask(at, "What does Section 300 Exception 4 say?")
    assert seen(at, "ANSWER-THREE"), "the session did not recover after an API error"


@check("edge")
def refusal_is_explained_not_stored():
    claude_on(True)
    STATE.update(mode="ok", requests=[], answers=["ANSWER-ONE [P1]."])
    at = start_case(new_app())
    history = len(at.session_state["case"].messages)
    STATE["mode"] = "refusal"
    ask(at, "Is this murder?")
    case = at.session_state["case"]
    assert case.turns[-1]["answer"] is None and case.turns[-1]["note"], "a declined answer must be explained"
    assert len(case.messages) == history, "a declined turn must not enter Claude's history"
    STATE["mode"] = "ok"


@check("edge")
def blank_input_is_rejected():
    claude_on(False)
    at = new_app()
    start_case(at, facts="   ")
    assert "case" not in at.session_state, "blank facts must not start a case"
    assert at.warning, "blank facts should get a message"
    start_case(at)
    n = len(at.session_state["case"].turns)
    ask(at, "   ")
    assert len(at.session_state["case"].turns) == n, "a blank question must not add a turn"


@check("correctness")
def claude_code_login_answers_without_api_key():
    claude_on(False, cli=str(FAKE_CLI))
    cli_answers("CLI-ONE: Section 304 [P1].", "CLI-TWO: private defence [P2].")
    STATE.update(mode="ok", requests=[])
    at = new_app()
    assert at.toggle[0].value and not at.toggle[0].proto.disabled, "Claude should be usable through Claude Code"
    assert seen(at, "Claude Code"), "the page should say answers come from the Claude Code login"
    start_case(at)
    assert seen(at, "CLI-ONE"), "the Claude Code answer is not shown"
    ask(at, "Can Ramesh claim the right of private defence?")
    assert seen(at, "CLI-TWO") and seen(at, "CLI-ONE")
    calls = cli_calls()
    answers = [c for c in calls if "--json-schema" not in c["argv"]]
    assert len(answers) == 2, f"expected 2 answer calls, got {len(answers)}"
    assert FACTS in answers[0]["stdin"] and "P1" in answers[0]["stdin"], "facts/passages not sent to Claude Code"
    assert "CLI-ONE" in answers[1]["stdin"], "the follow-up lost the earlier answer"
    assert all(FACTS not in " ".join(c["argv"]) for c in calls), "user text must go on stdin, not the command line"
    assert not STATE["requests"], "no API request expected without an API key"


@check("edge")
def api_key_takes_priority_over_claude_code():
    claude_on(True, cli=str(FAKE_CLI))
    cli_answers()
    STATE.update(mode="ok", requests=[], answers=["API-ANSWER [P1]."])
    at = start_case(new_app())
    assert seen(at, "API-ANSWER") and not cli_calls(), "with an API key the API should answer, not Claude Code"


@check("edge")
def privacy_switch_off_sends_nothing():
    claude_on(True, cli=str(FAKE_CLI))
    cli_answers()
    STATE.update(mode="ok", requests=[])
    at = new_app()
    at.toggle[0].set_value(False).run()
    start_case(at)
    ask(at, "What is the punishment for murder?")
    assert not STATE["requests"] and not cli_calls(), "the case left the computer with Claude switched off"
    assert at.warning or at.info, "the user should see that no answer was written"


@check("e2e")
def live_claude_code_answer():
    """Real Claude Code call (uses the user's plan limits): runs only with EVAL_LIVE=1."""
    if os.environ.get("EVAL_LIVE") != "1":
        print("      (skipped: set EVAL_LIVE=1 to make one real Claude Code call)")
        return
    import config
    claude_on(False, cli=config.CLAUDE_CLI)
    at = start_case(new_app())
    turn = at.session_state["case"].turns[-1]
    assert turn["answer"] and "[P" in turn["answer"], f"no cited answer from Claude Code: {turn['note']}"
    # planning falls back to a plain search when it fails, so check it really reached Claude Code
    assert not turn["note"] and len(turn["queries"]) > 1, f"search planning fell back: {turn['note']}"


@check("e2e")
def quick_search_still_works():
    claude_on(False)
    at = new_app()
    at.text_input[0].input("What is the punishment for murder?").run()
    assert not at.exception
    assert seen(at, "302"), "Quick search no longer finds Section 302"


@check("e2e")
def full_study_session_then_new_case():
    claude_on(True)
    STATE.update(mode="ok", requests=[], answers=["ANSWER-ONE [P1].", "ANSWER-TWO [P2].", "ANSWER-THREE [P1]."])
    at = start_case(new_app())
    ask(at, "Which judgments discuss sudden fights?")
    ask(at, "What evidence should I look for?")
    case = at.session_state["case"]
    assert len(case.turns) == 3 and all(t["answer"] for t in case.turns)
    assert len([m for m in case.messages if m["role"] == "assistant"]) == 3
    button(at, "Start a new case").click().run()
    assert "case" not in at.session_state and at.text_area, "Start a new case did not reset"
    STATE["answers"] = ["FRESH [P1]."]
    start_case(at, "A shopkeeper found that his employee took cash from the till every week for six months.")
    case = at.session_state["case"]
    assert len(case.turns) == 1 and "FRESH" in case.turns[0]["answer"]
    assert "Ramesh" not in json.dumps(answer_requests()[-1]["messages"]), "the old case leaked into the new one"


if __name__ == "__main__":
    failed = 0
    for group, fn in CHECKS:
        try:
            fn()
            print(f"PASS  [{group}] {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL  [{group}] {fn.__name__}\n" + "".join("      " + l for l in traceback.format_exc().splitlines(True)))
    claude_on(False)
    print(f"\n{len(CHECKS) - failed}/{len(CHECKS)} checks passed")
    sys.exit(1 if failed else 0)
