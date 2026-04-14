# ═══════════════════════════════════════════════════════════════
#  ingest.py  —  Step 1 of the RAG Pipeline: Ingestion
#
#  WHAT THIS FILE DOES (in order):
#    1. Scan the /data folder and load every PDF
#    2. Extract clean text from each page with pdfplumber
#    3. Split the text into overlapping chunks
#    4. Embed all chunks in batches using a local sentence-transformer
#    5. Save embeddings + metadata into ChromaDB (persists to disk)
#    6. Build a BM25 keyword index from the same chunks & save it
#
#  RUN THIS ONCE before starting the chatbot:
#    python ingest.py
#
#  After this, the vector_store/ folder holds your index.
#  The querying pipeline (retriever.py) loads from disk — no re-indexing.
# ═══════════════════════════════════════════════════════════════

import os
import re
import pickle
from pathlib import Path

import pdfplumber                          # reads PDFs including tables
import numpy as np
from tqdm import tqdm                      # progress bar
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi            # sparse keyword search
import chromadb                            # vector database
from chromadb.config import Settings

from config import (
    DATA_DIR, VECTOR_STORE_DIR, BM25_INDEX_PATH,
    EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE,
    CHUNK_SIZE, CHUNK_OVERLAP, COLLECTION_NAME
)


# ──────────────────────────────────────────────────────────────
#  STEP 1 — DOCUMENT LOADING
#  Load each PDF page-by-page and return a list of dicts.
#  We keep page numbers so we can cite them later.
# ──────────────────────────────────────────────────────────────

def load_documents(data_dir: Path) -> list[dict]:
    """
    Walk through data_dir, open every .pdf file, extract text
    page-by-page using pdfplumber.

    pdfplumber is preferred over pypdf because:
    - It handles multi-column layouts better
    - It can extract table data as structured text
    - Better Unicode/font support for ClearTax-style PDFs

    Returns:
        List of dicts, one per page:
        {
            "text":      str   — raw page text,
            "source":    str   — filename (e.g. "gst_guide.pdf"),
            "page":      int   — 1-based page number
        }
    """
    documents = []
    pdf_files = list(data_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    print(f"\n📂 Found {len(pdf_files)} PDF(s) in {data_dir}")

    for pdf_path in pdf_files:
        print(f"  Loading: {pdf_path.name}")
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    # extract_text() returns a string or None for blank pages
                    raw_text = page.extract_text()
                    if raw_text and raw_text.strip():
                        documents.append({
                            "text":   raw_text,
                            "source": pdf_path.name,
                            "page":   page_num
                        })
        except Exception as e:
            print(f"  ⚠️  Could not read {pdf_path.name}: {e}")

    print(f"✅ Loaded {len(documents)} pages total\n")
    return documents


# ──────────────────────────────────────────────────────────────
#  STEP 2 — TEXT CLEANING
#  PDFs often have noise: page numbers, watermarks, headers/footers.
#  This function scrubs the most common artefacts.
# ──────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Clean extracted page text:
    1. Remove standalone page number lines  (e.g. "- 12 -" or "Page 12")
    2. Collapse multiple blank lines into one
    3. Strip leading/trailing whitespace

    We do NOT aggressively strip because GST documents have meaningful
    newlines (clause numbers, bullet points).
    """
    # Remove lines that are ONLY a page number (common PDF artefact)
    # Pattern: optional dash, spaces, digits, optional dash
    text = re.sub(r'^\s*[-–]?\s*\d{1,4}\s*[-–]?\s*$', '', text, flags=re.MULTILINE)

    # Remove "Page X of Y" style footers
    text = re.sub(r'Page\s+\d+\s+(of\s+\d+)?', '', text, flags=re.IGNORECASE)

    # Collapse 3+ consecutive newlines → 2 (preserve paragraph breaks)
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Remove leftover whitespace-only lines
    lines = [line for line in text.split('\n') if line.strip()]
    return '\n'.join(lines)


# ──────────────────────────────────────────────────────────────
#  STEP 3 — TEXT CHUNKING
#
#  WHY CHUNK AT ALL?
#  Embedding models have a max input length (~512 tokens).
#  LLMs have a context window limit.
#  Chunking solves both problems and also improves retrieval
#  precision — we return only the relevant paragraph, not the
#  whole 50-page document.
#
#  STRATEGY: Recursive Character Splitting
#  The splitter tries to break on "\n\n" first (paragraph boundary),
#  then "\n" (line), then ". " (sentence), then " " (word).
#  This is the most context-preserving approach for mixed text.
# ──────────────────────────────────────────────────────────────

def chunk_documents(documents: list[dict]) -> list[dict]:
    """
    Split each page's text into smaller overlapping chunks.

    For each page, we:
    1. Clean the text
    2. Slide a window of CHUNK_SIZE characters across the text
       with CHUNK_OVERLAP characters of overlap between windows

    Returns:
        List of chunk dicts:
        {
            "text":       str   — the chunk text,
            "source":     str   — filename,
            "page":       int   — page number,
            "chunk_id":   int   — sequential index across all docs
        }
    """
    all_chunks = []
    chunk_id = 0

    # Separators tried in order — respects paragraph > line > sentence > word
    separators = ["\n\n", "\n", ". ", " ", ""]

    for doc in tqdm(documents, desc="Chunking pages"):
        text = clean_text(doc["text"])
        if not text:
            continue

        # --- Recursive split implementation (no LangChain dependency) ---
        # We implement a simple recursive split manually for clarity.
        chunks = _recursive_split(text, CHUNK_SIZE, CHUNK_OVERLAP, separators)

        for chunk_text in chunks:
            if len(chunk_text.strip()) < 50:   # skip tiny fragments
                continue
            all_chunks.append({
                "text":     chunk_text.strip(),
                "source":   doc["source"],
                "page":     doc["page"],
                "chunk_id": chunk_id
            })
            chunk_id += 1

    print(f"✅ Created {len(all_chunks)} chunks from {len(documents)} pages\n")
    return all_chunks


def _recursive_split(text: str, chunk_size: int, overlap: int, separators: list[str]) -> list[str]:
    """
    Helper: recursively split text trying each separator in order.
    Falls back to the next separator if a piece is still too long.
    """
    # Base case: text fits in one chunk
    if len(text) <= chunk_size:
        return [text]

    # Try each separator
    for sep in separators:
        if sep in text:
            # Split on this separator
            parts = text.split(sep)
            chunks = []
            current = ""

            for part in parts:
                candidate = current + (sep if current else "") + part
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    # Overlap: start new chunk with tail of previous
                    overlap_start = max(0, len(current) - overlap)
                    current = current[overlap_start:] + (sep if current else "") + part

            if current:
                chunks.append(current)

            # Recursively split any chunk that's still too large
            result = []
            for c in chunks:
                if len(c) > chunk_size:
                    result.extend(_recursive_split(c, chunk_size, overlap, separators[separators.index(sep)+1:]))
                else:
                    result.append(c)
            return result

    # Last resort: hard character split with overlap
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


# ──────────────────────────────────────────────────────────────
#  STEP 4 — EMBEDDING
#
#  WHAT IS AN EMBEDDING?
#  A numeric vector (list of floats) that captures the MEANING
#  of a piece of text. Two sentences with similar meaning will
#  have vectors that are close together in vector space
#  (measured by cosine similarity).
#
#  MODEL: BAAI/bge-base-en-v1.5
#  - Runs 100% locally on CPU (no API key needed)
#  - 768-dimensional output vectors
#  - One of the best free embedding models for English
#  - "bge" = BAAI General Embedding
#
#  BATCHING: We never embed one chunk at a time.
#  Batch embedding is ~10-50x faster because the model processes
#  multiple sequences in parallel on the GPU/CPU.
# ──────────────────────────────────────────────────────────────

def embed_chunks(chunks: list[dict], model: SentenceTransformer) -> np.ndarray:
    """
    Embed all chunk texts in batches.

    Returns:
        np.ndarray of shape (num_chunks, 768)
        Each row is the embedding vector for the corresponding chunk.
    """
    texts = [c["text"] for c in chunks]
    print(f"🔢 Embedding {len(texts)} chunks with batch_size={EMBEDDING_BATCH_SIZE}...")

    # show_progress_bar=True prints a tqdm bar during embedding
    # normalize_embeddings=True → unit vectors → cosine sim == dot product
    embeddings = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True      # important for cosine similarity
    )
    print(f"✅ Embeddings shape: {embeddings.shape}\n")
    return embeddings


# ──────────────────────────────────────────────────────────────
#  STEP 5 — VECTOR DATABASE STORAGE (ChromaDB)
#
#  WHAT IS A VECTOR DATABASE?
#  A specialised database that stores embedding vectors and lets
#  you query "which stored vectors are closest to this query vector?"
#  very efficiently (using HNSW approximate nearest neighbour index).
#
#  ChromaDB is chosen because:
#  - Runs embedded in your Python process (no separate server)
#  - Persists to disk — load once, query forever
#  - Supports metadata filtering (filter by source file, page)
# ──────────────────────────────────────────────────────────────

def store_in_chromadb(chunks: list[dict], embeddings: np.ndarray) -> None:
    """
    Save chunk texts, their embedding vectors, and metadata into ChromaDB.

    ChromaDB layout:
        Collection "gst_documents"
            ├── id:        unique string ID per chunk
            ├── embedding: 768-dim float vector
            ├── document:  the raw chunk text
            └── metadata:  {"source": "...", "page": N, "chunk_id": N}
    """
    # PersistentClient writes to disk automatically after every write
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))

    # get_or_create_collection: if collection already exists, reuse it;
    # otherwise create fresh. "hnsw:space":"cosine" = cosine distance metric.
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # ChromaDB add() expects Python lists (not numpy arrays)
    print("💾 Storing chunks in ChromaDB...")

    # We upsert in batches of 500 to avoid memory spikes
    batch_size = 500
    for i in tqdm(range(0, len(chunks), batch_size), desc="Storing batches"):
        batch_chunks = chunks[i : i + batch_size]
        batch_embeds = embeddings[i : i + batch_size]

        collection.add(
            ids        = [f"chunk_{c['chunk_id']}" for c in batch_chunks],
            embeddings = batch_embeds.tolist(),    # numpy → list
            documents  = [c["text"] for c in batch_chunks],
            metadatas  = [
                {"source": c["source"], "page": c["page"], "chunk_id": c["chunk_id"]}
                for c in batch_chunks
            ]
        )

    print(f"✅ ChromaDB now has {collection.count()} chunks stored\n")


# ──────────────────────────────────────────────────────────────
#  STEP 6 — BM25 INDEX
#
#  WHAT IS BM25?
#  BM25 (Best Match 25) is a classic keyword-based ranking algorithm.
#  Given a query, it scores documents by term frequency and
#  inverse document frequency — similar to how a search engine
#  ranks results for exact keyword matches.
#
#  WHY BM25 ALONGSIDE EMBEDDINGS? → Hybrid Search
#  Embeddings capture SEMANTIC meaning but can miss exact terms.
#  Example: query "Section 16(4) ITC reversal" — the embedding
#  may retrieve conceptually similar chunks, but BM25 will nail
#  the exact clause because it matches the literal string.
#
#  We run BOTH searches and merge with Reciprocal Rank Fusion (RRF)
#  in retriever.py. This is the #1 improvement over basic RAG.
# ──────────────────────────────────────────────────────────────

def build_bm25_index(chunks: list[dict]) -> None:
    """
    Tokenise all chunks and build a BM25Okapi index.
    Saves the index + chunk texts to disk as a pickle file.

    BM25Okapi is the most common BM25 variant:
    - 'k1' parameter controls term frequency saturation
    - 'b' parameter controls document length normalisation
    """
    BM25_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("🔍 Building BM25 keyword index...")

    # Tokenise: lowercase + split on whitespace/punctuation
    # GST documents have important terms like "IGST", "CGST", "ITC"
    # We keep them uppercase-aware by NOT lowercasing
    tokenised_corpus = [
        chunk["text"].lower().split()   # simple whitespace tokenisation
        for chunk in chunks
    ]

    # BM25Okapi stores term frequencies in a compressed format
    bm25 = BM25Okapi(tokenised_corpus)

    # Save: we pickle both the index AND the original chunk list
    # because BM25 returns positions, and we need the text + metadata
    payload = {
        "bm25":   bm25,
        "chunks": chunks    # full chunk dicts with text + metadata
    }
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(payload, f)

    print(f"✅ BM25 index saved to {BM25_INDEX_PATH}\n")


# ──────────────────────────────────────────────────────────────
#  MAIN — Orchestrate all steps
# ──────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  RAG GST Bot — Ingestion Pipeline")
    print("=" * 60)

    # ── 1. Load PDFs ──────────────────────────────────────────
    documents = load_documents(DATA_DIR)

    # ── 2 & 3. Chunk ─────────────────────────────────────────
    chunks = chunk_documents(documents)

    # ── 4. Load embedding model (downloaded once, cached) ────
    print(f"📥 Loading embedding model: {EMBEDDING_MODEL}")
    print("   (First run downloads ~400MB; subsequent runs use cache)")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    # ── 5. Embed all chunks in batches ───────────────────────
    embeddings = embed_chunks(chunks, embedder)

    # ── 6. Store in ChromaDB ─────────────────────────────────
    store_in_chromadb(chunks, embeddings)

    # ── 7. Build BM25 index ──────────────────────────────────
    build_bm25_index(chunks)

    print("=" * 60)
    print("✅ Ingestion complete! You can now run:  streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
