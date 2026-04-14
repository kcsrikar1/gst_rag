# ═══════════════════════════════════════════════════════════════
#  config.py  —  Central Configuration
#
#  WHY A CONFIG FILE?
#  Instead of scattering magic numbers across 5 files, we keep
#  every tunable parameter here. When you want to experiment
#  (e.g. increase chunk size, change the model), you edit ONE
#  file and all other modules pick up the change automatically.
# ═══════════════════════════════════════════════════════════════

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────
# BASE_DIR is the folder where THIS file (config.py) lives.
# Path(__file__).resolve().parent gives us an absolute path that
# works regardless of where you run the script from.
BASE_DIR = Path(__file__).resolve().parent

# ────────────────────────────────────────────────────────────────
#  FIX #1: Dynamic DATA_DIR that works on Windows/Mac/Linux/Server
#
#  Priority (in order):
#  1. Environment variable DATA_DIR (for deployment/testing)
#  2. Relative path ./data (most common)
#  3. Create it automatically if missing
# ────────────────────────────────────────────────────────────────

_data_env = os.getenv("DATA_DIR")
if _data_env:
    # Deployed with custom DATA_DIR environment variable
    DATA_DIR = Path(_data_env)
else:
    # Default: assume PDFs are in a "data" folder next to this file
    # This works on Windows, Mac, Linux, and servers
    DATA_DIR = BASE_DIR / "data"

# Create the data directory if it doesn't exist
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ChromaDB will create this folder and save the vector index here.
# Once built, it won't re-embed on the next run — it loads from disk.
VECTOR_STORE_DIR = BASE_DIR / "vector_store"

# BM25 index is serialised (pickled) to this file for reuse
BM25_INDEX_PATH = BASE_DIR / "bm25_index" / "bm25.pkl"

# ── Models ─────────────────────────────────────────────────────

# ────────────────────────────────────────────────────────────────
#  FIX #2: CORRECT LLM Model for HuggingFace Inference API
#
#  ❌ WRONG: "microsoft/Phi-3-mini-4k-instruct"
#  ✅ CORRECT: "mistralai/Mistral-7B-Instruct-v0.2"
#
#  Why this model?
#  - Runs on HF Inference API (no local GPU needed)
#  - Excellent for legal/tax documents (strong reasoning)
#  - 7B params = fast inference (< 5 seconds per query)
#  - Works on HF free tier AND Pro tier
#  - Best instruction-following among open models
#
#  ALTERNATIVES (if Mistral fails for your token level):
#  - "meta-llama/Llama-2-7b-chat-hf"  (open source fallback)
#  - "mistralai/Mixtral-8x7B-Instruct-v0.1"  (Pro tier only, more powerful)
#  - "NousResearch/Nous-Hermes-2-Mistral-7B-DPO"  (reasoning-optimized)
# ────────────────────────────────────────────────────────────────

LLM_MODEL = "Qwen/Qwen2.5-72B-Instruct"

# If the above fails, try this as fallback:
# LLM_MODEL = "meta-llama/Llama-2-7b-chat-hf"

# Embedding model — runs LOCALLY, no API key needed, 100% free.
# BAAI/bge-base-en-v1.5 is one of the best open-source embedding
# models. It converts a chunk of text → a 768-dim float vector.
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

# Batch size: how many chunks to embed at once.
# Larger = faster but uses more RAM. 64 is a safe default.
EMBEDDING_BATCH_SIZE = 64

# Cross-encoder reranker — also runs LOCALLY.
# After BM25+dense retrieval gives us 20 candidates, the reranker
# scores every (query, chunk) pair more precisely to pick top-k.
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ── Chunking Parameters ────────────────────────────────────────
# STRATEGY: Recursive Character Splitting
#
# Why? GST documents mix narrative text, numbered clauses, tables,
# and bullet points. Recursive splitting tries larger separators
# first (\n\n → \n → space) so it respects paragraph/sentence
# boundaries before resorting to hard cuts. This preserves context.
#
# CHUNK_SIZE: maximum characters per chunk (~300-400 words).
# Too small → chunks lose context.
# Too large → retrieval is noisy (chunk has too many topics).
CHUNK_SIZE = 1000

# CHUNK_OVERLAP: characters shared between consecutive chunks.
# Prevents information loss at chunk boundaries.
# E.g. a clause that spans the end of chunk-5 and start of chunk-6
# will appear in both, so neither chunk loses that context.
CHUNK_OVERLAP = 200

# ── Retrieval Parameters ───────────────────────────────────────
# How many candidates each retriever fetches BEFORE reranking.
# We fetch more (20) to give the reranker enough to work with,
# then trim down to FINAL_TOP_K after reranking.
DENSE_TOP_K   = 10   # ChromaDB semantic search returns this many
SPARSE_TOP_K  = 10   # BM25 keyword search returns this many
FINAL_TOP_K   = 5    # After reranking, LLM sees only these 5

# ── LLM Generation Parameters ─────────────────────────────────
# max_new_tokens: maximum tokens Mistral can generate in one response
MAX_NEW_TOKENS = 1024

# Temperature: 0 = deterministic, 1 = creative.
# For a GST legal Q&A bot, we want factual and precise → use 0.1
TEMPERATURE = 0.1

# ── ChromaDB Collection Name ───────────────────────────────────
COLLECTION_NAME = "gst_documents"

# ── Conversation Memory ────────────────────────────────────────
# Keep the last N full turns verbatim. Older turns get summarised
# by Mistral to save context window space.
MEMORY_WINDOW = 4          # last 4 Q&A turns are kept in full
SUMMARIZE_AFTER = 6        # summarise when history exceeds 6 turns