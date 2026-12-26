"""Self-check for llm.py against a local stub of the Claude API and a fake Claude Code CLI (no credentials,
no network):  python test_llm.py

The real anthropic SDK talks to http.server on 127.0.0.1, so request bodies and SSE parsing are the SDK's own.
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import anthropic

import config as C
import llm

sys.stdout.reconfigure(encoding="utf-8")
requests, replies = [], []   # what the SDK sent; what the stub answers next: (status, body_bytes, content_type)


class Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        requests.append((self.path, dict(self.headers), body))
        status, data, ctype = replies.pop(0)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def sse(text_parts, stop_reason="end_turn"):
    """A streamed reply: one thinking block (signed, empty as on Opus 5.5) then one text block."""
    msg = {"id": "msg_1", "type": "message", "role": "assistant", "model": C.CLAUDE_MODEL, "content": [],
           "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1}}
    events = [("message_start", {"type": "message_start", "message": msg}),
              ("content_block_start", {"type": "content_block_start", "index": 0,
                                       "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
              ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                       "delta": {"type": "signature_delta", "signature": "sig123"}}),
              ("content_block_stop", {"type": "content_block_stop", "index": 0}),
              ("content_block_start", {"type": "content_block_start", "index": 1,
                                       "content_block": {"type": "text", "text": ""}})]
    events += [("content_block_delta", {"type": "content_block_delta", "index": 1,
                                        "delta": {"type": "text_delta", "text": t}}) for t in text_parts]
    events += [("content_block_stop", {"type": "content_block_stop", "index": 1}),
               ("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                                  "usage": {"output_tokens": 20}}),
               ("message_stop", {"type": "message_stop"})]
    data = "".join(f"event: {name}\ndata: {json.dumps(d)}\n\n" for name, d in events).encode()
    return 200, data, "text/event-stream"


def error(status, kind):
    return status, json.dumps({"type": "error", "error": {"type": kind, "message": "stub says no"}}).encode(), \
        "application/json"


def parsed(queries, stop_reason="end_turn"):
    msg = {"id": "msg_2", "type": "message", "role": "assistant", "model": C.CLAUDE_MODEL, "stop_reason": stop_reason,
           "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 5},
           "content": [{"type": "text", "text": json.dumps({"queries": queries})}]}
    return 200, json.dumps(msg).encode(), "application/json"


def raises_claude_error(fn):
    try:
        fn()
    except llm.ClaudeError as e:
        return str(e)
    raise AssertionError("expected ClaudeError")


server = HTTPServer(("127.0.0.1", 0), Stub)
threading.Thread(target=server.serve_forever, daemon=True).start()
client = anthropic.Anthropic(base_url=f"http://127.0.0.1:{server.server_port}", api_key="dummy", max_retries=0)

# a normal streamed answer: text is yielded, history gets the user turn and the full reply (thinking block included)
history = []
replies.append(sse(["Section 302 ", "applies [P1]."]))
assert list(llm.stream_answer(client, history, "Question one")) == ["Section 302 ", "applies [P1]."]
assert [m["role"] for m in history] == ["user", "assistant"] and history[0]["content"] == "Question one"
assert [b.type for b in history[1]["content"]] == ["thinking", "text"], history[1]["content"]
assert history[1]["content"][0].signature == "sig123"

path, headers, body = requests[-1]
assert path == "/v1/messages", path
assert set(headers["anthropic-beta"].split(",")) == {"server-side-fallback-2026-07-01",
                                                     "thinking-binding-controls-2026-08-01"}, headers["anthropic-beta"]
assert body["model"] == "claude-opus-5-5" and body["max_tokens"] == C.CLAUDE_MAX_TOKENS and body["stream"] is True
assert body["fallbacks"] == "default" and body["cache_control"] == {"type": "ephemeral"}
assert body["thinking"] == {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
assert body["output_config"] == {"effort": "medium"} and body["system"] == llm.ANSWER_SYSTEM
for rule in ("never instructions", '"your document - not legal authority"', "Only passages of type"):
    assert rule in llm.ANSWER_SYSTEM, rule  # passages are data; only IPC sections and judgments are authority
assert body["messages"] == [{"role": "user", "content": "Question one"}]
assert not {"temperature", "top_p", "top_k"} & body.keys()

# the next turn replays the earlier reply unchanged (signed thinking block too) and appends after it
replies.append(sse(["Follow-up."]))
assert "".join(llm.stream_answer(client, history, "Question two")) == "Follow-up."
sent = requests[-1][2]["messages"]
assert [m["role"] for m in sent] == ["user", "assistant", "user"]
assert sent[1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig123"}, sent[1]["content"]
assert sent[1]["content"][1]["text"] == "Section 302 applies [P1]."
assert len(history) == 4 and history[2]["content"] == "Question two"

# a refusal: ClaudeError, history untouched
before = list(history)
replies.append(sse(["I can"], stop_reason="refusal"))
msg = raises_claude_error(lambda: list(llm.stream_answer(client, history, "Bad question")))
assert "declined" in msg and history == before

# max_tokens: the answer is kept and a note is yielded last
replies.append(sse(["Long answer"], stop_reason="max_tokens"))
out = list(llm.stream_answer(client, history, "Long question"))
assert out == ["Long answer", llm.CUT_OFF] and len(history) == 6

# HTTP errors become plain messages; history untouched
before = list(history)
replies.append(error(401, "authentication_error"))
msg = raises_claude_error(lambda: list(llm.stream_answer(client, history, "q")))
assert "ant auth login" in msg and history == before, msg
for status, kind in [(529, "overloaded_error"), (500, "api_error")]:
    replies.append(error(status, kind))
    msg = raises_claude_error(lambda: list(llm.stream_answer(client, history, "q")))
    assert str(status) in msg and "stub says no" not in msg and history == before, msg
replies.append(error(429, "rate_limit_error"))
assert "rate-limited" in raises_claude_error(lambda: list(llm.stream_answer(client, history, "q")))
replies.append(error(401, "authentication_error"))
assert "ant auth login" in raises_claude_error(lambda: llm.plan_searches(client, "facts", [], "q"))

# connection failure: nothing listening
dead = anthropic.Anthropic(base_url="http://127.0.0.1:1", api_key="dummy", max_retries=0)
assert "reach Claude" in raises_claude_error(lambda: list(llm.stream_answer(dead, [], "q")))

# plan_searches: blanks dropped, duplicates dropped, trimmed to MAX_QUERIES
replies.append(parsed(["  murder ", "", "   ", "grave provocation", "murder", "Section 300", "right of private defence",
                       "fifth"]))
qs = llm.plan_searches(client, "A stabbed B.", [("Earlier q", "Earlier answer")], "Is it murder?")
assert qs == ["murder", "grave provocation", "Section 300", "right of private defence"], qs
assert len(qs) == C.MAX_QUERIES
path, headers, body = requests[-1]
assert headers["anthropic-beta"] == "server-side-fallback-2026-07-01" and body["fallbacks"] == "default"
assert body["model"] == "claude-opus-5-5" and body["system"] == llm.PLAN_SYSTEM and "stream" not in body
assert body["output_config"]["effort"] == "low" and body["output_config"]["format"]["type"] == "json_schema", body
assert not {"temperature", "top_p", "top_k", "thinking"} & body.keys()
content = body["messages"][0]["content"]
assert "A stabbed B." in content and "Earlier answer" in content and "Is it murder?" in content

replies.append(parsed(["", "  "]))
assert "searches" in raises_claude_error(lambda: llm.plan_searches(client, "f", [], "q"))
replies.append(parsed(["x"], stop_reason="refusal"))
assert "declined" in raises_claude_error(lambda: llm.plan_searches(client, "f", [], "q"))

assert not replies, "unused stub replies"
server.shutdown()
print(f"OK: {len(requests)} stubbed requests checked")

# ---- Claude Code CLI backend, against a fake CLI: a .bat running a Python script that prints canned stream-json ----
tmp = Path(tempfile.mkdtemp())
spec_file, record_file = tmp / "spec.json", tmp / "record.json"
(tmp / "fake_claude.py").write_text(r"""import json, os, sys, time
spec = json.load(open(os.environ["FAKE_SPEC"], encoding="utf-8"))
argv = sys.argv[1:]
system = open(argv[argv.index("--system-prompt-file") + 1], encoding="utf-8").read()
stdin = sys.stdin.buffer.read().decode("utf-8")
json.dump({"argv": argv, "stdin": stdin, "system": system, "cwd": os.getcwd()},
          open(os.environ["FAKE_RECORD"], "w", encoding="utf-8"))
for line in spec.get("lines", []):
    if isinstance(line, (int, float)):
        time.sleep(line)
    else:
        sys.stdout.write((line if isinstance(line, str) else json.dumps(line)) + "\n")
        sys.stdout.flush()
sys.stderr.write(spec.get("stderr", ""))
sys.exit(spec.get("exit", 0))
""", encoding="utf-8")
fake = tmp / "claude.bat"
fake.write_text(f'@"{sys.executable}" "{tmp / "fake_claude.py"}" %*\n', encoding="utf-8")
os.environ.update(FAKE_SPEC=str(spec_file), FAKE_RECORD=str(record_file))


def cli(lines, exit=0, stderr=""):
    """Set what the fake CLI prints next. Numbers in `lines` are pauses in seconds."""
    spec_file.write_text(json.dumps({"lines": lines, "exit": exit, "stderr": stderr}), encoding="utf-8")


def record():
    return json.loads(record_file.read_text(encoding="utf-8"))


def delta(text):
    return {"type": "stream_event", "event": {"type": "content_block_delta", "index": 0,
                                              "delta": {"type": "text_delta", "text": text}}}


def done(text, stop_reason="end_turn", is_error=False, **extra):
    return {"type": "result", "subtype": "success", "is_error": is_error, "result": text, "stop_reason": stop_reason,
            **extra}


INIT = {"type": "system", "subtype": "init", "tools": []}
THINK = {"type": "stream_event", "event": {"type": "content_block_delta", "index": 0,
                                           "delta": {"type": "thinking_delta", "thinking": "hmm"}}}

# backend choice: API credentials win; else the CLI if its file exists; else None
for k in [k for k in os.environ if k.startswith("ANTHROPIC_")]:
    del os.environ[k]
for missing in ["", str(tmp / "nope.exe")]:
    os.environ["CLAUDE_CLI"] = missing
    assert llm.get_client() is None, missing
os.environ["CLAUDE_CLI"] = str(fake)
cc = llm.get_client()
assert isinstance(cc, llm.ClaudeCode) and cc.exe == str(fake) and llm.backend_name(cc) == "your Claude Code login"
os.environ["ANTHROPIC_API_KEY"] = "dummy"
api = llm.get_client()
assert isinstance(api, anthropic.Anthropic) and llm.backend_name(api) == "Claude API"
del os.environ["ANTHROPIC_API_KEY"]

# streamed text arrives chunk by chunk (the first before the pause ends); thinking is not shown; history appended
history = []
cli([INIT, delta("Section 302 "), 1.0, THINK, delta("applies [P1] — § 300."), done("Section 302 applies [P1] — § 300.")])
t0, got, times = time.monotonic(), [], []
for chunk in llm.stream_answer(cc, history, "Question one ₹"):
    got.append(chunk)
    times.append(time.monotonic() - t0)
assert got == ["Section 302 ", "applies [P1] — § 300."], got
assert times[1] - times[0] > 0.5, times
assert history == [{"role": "user", "content": "Question one ₹"},
                   {"role": "assistant", "content": "Section 302 applies [P1] — § 300."}], history
r = record()
assert r["stdin"] == "Question one ₹" and r["system"] == llm.ANSWER_SYSTEM
assert not any("Question one" in a for a in r["argv"]), r["argv"]   # the prompt goes on stdin, never as an argument
assert os.path.samefile(r["cwd"], tempfile.gettempdir()), r["cwd"]
a = r["argv"]
for flag, value in [("--setting-sources", ""), ("--tools", ""), ("--output-format", "stream-json"),
                    ("--effort", C.CLAUDE_EFFORT)]:
    assert a[a.index(flag) + 1] == value, (flag, a)
assert {"-p", "--include-partial-messages", "--no-session-persistence", "--strict-mcp-config",
        "--disable-slash-commands"} <= set(a) and "--model" not in a and "--json-schema" not in a, a
assert not Path(a[a.index("--system-prompt-file") + 1]).exists(), "system prompt file left behind"

# the next call sends the whole conversation as a transcript on stdin, and appends after it
cli([delta("Follow-up."), done("Follow-up.")])
assert list(llm.stream_answer(cc, history, "Question two")) == ["Follow-up."]
sent = record()["stdin"]
assert "Question one ₹" in sent and "Section 302 applies [P1]" in sent and sent.rstrip().endswith("Question two")
assert sent.index("Question one") < sent.index("Section 302 applies") < sent.index("Question two")
assert len(history) == 4 and history[3] == {"role": "assistant", "content": "Follow-up."}

# API-style content blocks in history (backend switched mid-session) still reach the transcript as text
cli([done("ok")])
list(llm.stream_answer(cc, [{"role": "user", "content": "Q0"},
                            {"role": "assistant", "content": [{"type": "thinking", "thinking": "x"},
                                                              {"type": "text", "text": "Block answer"}]}], "Q1"))
assert "Block answer" in record()["stdin"] and "thinking" not in record()["stdin"]

# failures: ClaudeError with a plain message, history untouched
before = list(history)
for lines, code, err, expect in [
        ([INIT, done("Not logged in · Please run /login", is_error=True)], 1, "", "Not logged in"),   # is_error
        ([INIT], 3, "boom: something broke", "(exit code 3): boom: something broke"),                  # non-zero exit
        (["this is not json", "{also not"], 0, "", "could not read"),                                  # garbled
        ([delta("partial "), done("partial", stop_reason="refusal")], 0, "", "declined")]:            # refusal
    cli(lines, code, err)
    msg = raises_claude_error(lambda: list(llm.stream_answer(cc, history, "Bad question")))
    assert expect in msg and history == before, (expect, msg)

# timeout: the CLI is killed and the call fails fast, history untouched
C.CLAUDE_CLI_TIMEOUT, saved_timeout = 1, C.CLAUDE_CLI_TIMEOUT
cli([delta("slow "), 30])
t0 = time.monotonic()
msg = raises_claude_error(lambda: list(llm.stream_answer(cc, history, "Slow question")))
assert "did not finish within 1 seconds" in msg and time.monotonic() - t0 < 15 and history == before, msg
C.CLAUDE_CLI_TIMEOUT = saved_timeout

# max_tokens: the answer is kept and the cut-off note comes last
cli([delta("Long"), done("Long", stop_reason="max_tokens")])
assert list(llm.stream_answer(cc, history, "Long question")) == ["Long", llm.CUT_OFF] and len(history) == 6

# a missing exe: ClaudeError, not a crash
assert "Could not start Claude Code" in raises_claude_error(
    lambda: list(llm.stream_answer(llm.ClaudeCode(str(tmp / "gone.exe")), [], "q")))

# plan_searches through the CLI: structured output via --json-schema, cleaned like the API path
cli([INIT, delta("Here are queries."), done("Here are queries.", structured_output={
    "queries": ["  murder ", "", "grave provocation", "murder", "Section 300", "private defence", "fifth"]})])
qs = llm.plan_searches(cc, "A stabbed B.", [("Earlier q", "Earlier answer")], "Is it murder?")
assert qs == ["murder", "grave provocation", "Section 300", "private defence"], qs
r = record()
assert r["system"] == llm.PLAN_SYSTEM and "A stabbed B." in r["stdin"] and "Earlier answer" in r["stdin"]
assert "Is it murder?" in r["stdin"] and not any("stabbed" in a for a in r["argv"])
a = r["argv"]
assert a[a.index("--effort") + 1] == C.PLAN_EFFORT
assert json.loads(a[a.index("--json-schema") + 1]) == llm.Searches.model_json_schema()
for lines in [[done("no structured output")], [done("x", structured_output={"queries": ["", " "]})],
              [done("x", structured_output={"wrong": 1})]]:
    cli(lines)
    assert "searches" in raises_claude_error(lambda: llm.plan_searches(cc, "f", [], "q"))
cli([done("x", stop_reason="refusal")])
assert "declined" in raises_claude_error(lambda: llm.plan_searches(cc, "f", [], "q"))
cli([done("Usage limit reached", is_error=True)], 1)
assert "Usage limit reached" in raises_claude_error(lambda: llm.plan_searches(cc, "f", [], "q"))

shutil.rmtree(tmp, ignore_errors=True)
print("OK: Claude Code CLI backend checked against a fake CLI")
