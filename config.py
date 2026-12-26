"""Central configuration for the Indian Penal Code RAG pipeline."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_IPC = DATA_DIR / "raw" / "ipc.json"                          # every IPC section, merged from two public copies
RAW_JUDGMENTS = DATA_DIR / "raw" / "judgments.jsonl"             # the Supreme Court judgments that were picked
USER_DOCS = Path(os.environ.get("LEGAL_RAG_USER_DOCS") or DATA_DIR / "user_docs")    # drop your own PDFs / TXT files here
INDEX_DIR = ROOT / "index"                                       # IPC + judgments (tracked by git)
USER_INDEX_DIR = Path(os.environ.get("LEGAL_RAG_USER_INDEX") or ROOT / "index_user")  # your own documents only (git-ignored)

# --- Models (all run locally on CPU; downloaded once from Hugging Face) ---
EMBED_MODEL = "BAAI/bge-small-en-v1.5"      # bi-encoder: fast first-stage recall
# Cross-encoder: precise relevance score. Measured on a 4-core laptop CPU: 2-3 s per search.
# BAAI/bge-reranker-base took 31-46 s per search on the same machine.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# --- Chunking ---
# 150 words + heading stays under the embedder's 384-token limit (220-word chunks did not: 26% were cut off).
CHUNK_WORDS = 150
CHUNK_OVERLAP = 40       # words carried over (whole sentences only) so a point is not split mid-thought

# --- Retrieval ---
DENSE_CANDIDATES = 60    # top-N from vector search
BM25_CANDIDATES = 60     # top-N from keyword search (catches "Section 302", "498A", party names)
RERANK_CANDIDATES = 30   # fused pool sent to the cross-encoder
STATUTE_CANDIDATES = 10  # plus the closest IPC sections, which the two lists above tend to miss
TOP_K = 6                # max chunks returned to the user

# Relevance threshold on the cross-encoder probability (sigmoid of logit, 0..1).
# It is applied to the reranker, NOT to raw cosine similarity. Measured in calibration.log: passages
# from the right document have a median cosine of 0.73 and the others 0.72, and only 8% reach 0.80.
# On the reranker, 0.80 returned the expected document for 37 of 42 test questions, 5.5 passages on
# average, and nothing for off-topic questions.
THRESHOLD = 0.80
# When fewer than MIN_RESULTS passages clear the threshold, the closest passages scoring at least
# CLOSEST_FLOOR are shown too, marked as below the threshold. Measured: off-topic questions never scored
# above 0.001; every everyday legal question tested had a passage at 0.22 or more; most passages
# scoring between 0.01 and 0.05 were unrelated.
MIN_RESULTS = 5
CLOSEST_FLOOR = 0.05
MAX_CHUNKS_PER_CASE = 3  # diversity: avoid 6 near-identical chunks from one judgment
STATUTE_SLOTS = 2        # the Code before case law: up to 2 sections lead the list when they clear the threshold

# --- Claude (optional; "Study a case" in app.py) ---
CLAUDE_MODEL = "claude-opus-5-5"
CLAUDE_EFFORT = "medium"      # answers; low | medium | high | xhigh | max
PLAN_EFFORT = "low"           # search planning is a small task
CLAUDE_MAX_TOKENS = 64000     # thinking counts toward it; answers are streamed so no timeout risk
MAX_QUERIES = 4               # searches planned per question
STUDY_PASSAGES = 12           # most passages added to one turn
# With no API credentials, answers go through the local Claude Code login (env var CLAUDE_CLI overrides; empty = off).
# The exe itself, not the npm shim claude.cmd: cmd.exe mangles arguments that contain quotes or newlines.
CLAUDE_CLI = next((str(p) for p in [
    Path(os.environ.get("APPDATA", "~")) / "npm/node_modules/@anthropic-ai/claude-code/bin/claude.exe",
    Path.home() / ".local/bin/claude.exe",   # the native installer
] if p.is_file()), "")
CLAUDE_CLI_TIMEOUT = 600      # seconds for one Claude Code call; long answers stream for minutes
