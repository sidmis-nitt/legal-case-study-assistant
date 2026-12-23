"""Central configuration for the Legal RAG pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_CASES = DATA_DIR / "raw" / "cases.jsonl"     # downloaded public case law
USER_DOCS = DATA_DIR / "user_docs"               # drop your own PDFs / TXT files here
INDEX_DIR = ROOT / "index"

# --- Models (all run locally on CPU; downloaded once from Hugging Face) ---
EMBED_MODEL = "BAAI/bge-small-en-v1.5"      # bi-encoder: fast first-stage recall
# Cross-encoder: precise relevance score. Measured on a 4-core laptop CPU: 2-3 s per search.
# BAAI/bge-reranker-base took 31-46 s per search on the same machine.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# --- Chunking ---
CHUNK_WORDS = 220        # ~300 tokens: one or two legal paragraphs
CHUNK_OVERLAP = 40       # words carried over so holdings aren't split mid-thought

# --- Retrieval ---
DENSE_CANDIDATES = 60    # top-N from vector search
BM25_CANDIDATES = 60     # top-N from keyword search (catches citations, "§ 1983", names)
RERANK_CANDIDATES = 30   # fused pool sent to the cross-encoder
TOP_K = 6                # max chunks returned to the user
MIN_K = 5                # target lower bound (only if enough chunks clear the threshold)

# Relevance threshold on the cross-encoder probability (sigmoid of logit, 0..1).
# It is applied to the reranker, NOT to raw cosine similarity. Measured in calibration.log:
# passages from the correct case have a median cosine of 0.74 and only 9% reach 0.80, so a
# 0.8 cosine cut-off would discard most correct answers. On the reranker, 0.80 kept the correct
# case in the results for 23 of 24 test questions and returned nothing for off-topic questions.
THRESHOLD = 0.80
MAX_CHUNKS_PER_CASE = 3  # diversity: avoid 6 near-identical chunks from one opinion
