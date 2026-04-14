# ═══════════════════════════════════════════════════════════════
#  retriever.py  —  Step 2 of the RAG Pipeline: Hybrid Retrieval
#
#  ARCHITECTURE (what happens when a query comes in):
#
#  User query
#      │
#      ├──► Dense Search (ChromaDB)  ──► top-10 by cosine similarity
#      │       embed query → nearest vectors
#      │
#      └──► Sparse Search (BM25)     ──► top-10 by keyword score
#               tokenise query → BM25.get_scores()
#              │
#              ▼
#         RRF Fusion ──────────────────► merged top-20 candidates
#              │
#              ▼
#         Cross-Encoder Reranking ──── ► final top-5 (passed to LLM)
#
#  WHY THIS BEATS BASIC RAG:
#  Basic RAG → only semantic search → misses exact legal terms
#  Hybrid RAG → semantic + keyword combined → best of both worlds
#  + Reranking → more precise relevance scoring than dot-product alone
# ═══════════════════════════════════════════════════════════════

import os
import pickle
from pathlib import Path

import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

from config import (
    VECTOR_STORE_DIR, BM25_INDEX_PATH,
    EMBEDDING_MODEL, RERANKER_MODEL,
    DENSE_TOP_K, SPARSE_TOP_K, FINAL_TOP_K,
    COLLECTION_NAME
)


class HybridRetriever:
    """
    Encapsulates the full retrieval pipeline:
      Dense search + Sparse BM25 search → RRF fusion → Cross-encoder reranking
    """

    def __init__(self):
        # ── Load embedding model (local, no API) ───────────────
        # Same model used during ingestion — MUST be identical,
        # otherwise query embeddings and chunk embeddings live in
        # different vector spaces and similarity is meaningless.
        print("🔧 Loading embedding model...")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)

        # ── Load ChromaDB collection ────────────────────────────
        # PersistentClient reads from the folder written by ingest.py
        print("🔧 Loading ChromaDB...")
        chroma_client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))
        self.collection = chroma_client.get_collection(name=COLLECTION_NAME)
        print(f"   ChromaDB has {self.collection.count()} chunks indexed")

        # ── Load BM25 index ─────────────────────────────────────
        print("🔧 Loading BM25 index...")
        with open(BM25_INDEX_PATH, "rb") as f:
            payload = pickle.load(f)
        self.bm25   = payload["bm25"]    # BM25Okapi object
        self.chunks = payload["chunks"]  # list of chunk dicts (text + metadata)

        # ── Load Cross-Encoder Reranker (local, no API) ─────────
        # A cross-encoder is a BERT-like model that takes
        # (query, document) as a pair and outputs a relevance score.
        # It's slower than embedding similarity but MUCH more accurate.
        # We use it AFTER the fast dual-encoder retrieval to refine.
        print("🔧 Loading cross-encoder reranker...")
        self.reranker = CrossEncoder(RERANKER_MODEL)
        print("✅ Retriever ready\n")


    # ──────────────────────────────────────────────────────────
    #  Dense Search (Semantic)
    #  Embed the query → find chunks with closest embedding vectors
    # ──────────────────────────────────────────────────────────

    def _dense_search(self, query: str, k: int) -> list[dict]:
        """
        Embed the query and retrieve top-k nearest chunks from ChromaDB.

        COSINE SIMILARITY: measures the angle between two vectors.
        Score of 1.0 = identical meaning, 0 = unrelated, -1 = opposite.
        ChromaDB returns chunks with the smallest cosine DISTANCE
        (= 1 - cosine_similarity), so lower distance = more relevant.

        Returns list of chunk dicts with an added "dense_score" field.
        """
        # Embed query — same model, same vector space as stored chunks
        query_embedding = self.embedder.encode(
            [query],
            normalize_embeddings=True   # unit vector for cosine sim
        )[0].tolist()

        # Query ChromaDB: returns the k chunks with smallest cosine distance
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )

        # Unpack ChromaDB's nested-list response format
        docs      = results["documents"][0]      # list of chunk texts
        metadatas = results["metadatas"][0]      # list of metadata dicts
        distances = results["distances"][0]      # list of float distances

        # Convert distance → similarity score (just for readability)
        dense_results = []
        for text, meta, dist in zip(docs, metadatas, distances):
            dense_results.append({
                "text":        text,
                "source":      meta.get("source", "unknown"),
                "page":        meta.get("page", 0),
                "chunk_id":    meta.get("chunk_id", -1),
                "dense_score": round(1 - dist, 4)   # similarity ∈ [0,1]
            })
        return dense_results


    # ──────────────────────────────────────────────────────────
    #  Sparse Search (BM25 Keyword)
    #  Tokenise query → score all chunks by term frequency
    # ──────────────────────────────────────────────────────────

    def _sparse_search(self, query: str, k: int) -> list[dict]:
        """
        Run BM25 over all stored chunks and return top-k by keyword score.

        BM25 formula considers:
        - tf  (term frequency): how often the query word appears in the chunk
        - idf (inverse doc frequency): rare words score higher than common words
        - length normalisation: shorter chunks aren't unfairly penalised

        Best for: exact GST terms, section numbers, form names (GSTR-1, ITC-04…)
        """
        # Tokenise query the same way we tokenised the corpus
        query_tokens = query.lower().split()

        # BM25Okapi.get_scores() returns a score for EVERY chunk in the corpus
        scores = self.bm25.get_scores(query_tokens)  # shape: (num_chunks,)

        # Get indices of top-k scores (argsort descending)
        top_indices = np.argsort(scores)[::-1][:k]

        sparse_results = []
        for idx in top_indices:
            if scores[idx] < 0.01:   # skip essentially zero-score chunks
                continue
            chunk = self.chunks[idx]
            sparse_results.append({
                "text":         chunk["text"],
                "source":       chunk["source"],
                "page":         chunk["page"],
                "chunk_id":     chunk["chunk_id"],
                "sparse_score": round(float(scores[idx]), 4)
            })
        return sparse_results


    # ──────────────────────────────────────────────────────────
    #  Reciprocal Rank Fusion (RRF)
    #
    #  HOW IT WORKS:
    #  Each retriever returns a ranked list of chunks.
    #  RRF assigns a score to each chunk based on its RANK position:
    #
    #      rrf_score(chunk) = Σ  1 / (k + rank)
    #                        all lists
    #
    #  k=60 is the standard constant (dampens the advantage of rank-1)
    #  A chunk that appears in BOTH lists at rank 3 and rank 5 beats
    #  a chunk that appears only in one list at rank 1.
    #
    #  WHY NOT JUST AVERAGE SCORES?
    #  Dense scores (cosine) and sparse scores (BM25) are on completely
    #  different scales. RRF uses only ranks → scale-agnostic.
    # ──────────────────────────────────────────────────────────

    def _reciprocal_rank_fusion(
        self,
        dense_results:  list[dict],
        sparse_results: list[dict],
        k: int = 60
    ) -> list[dict]:
        """
        Merge dense and sparse result lists using RRF.

        Returns a combined list of unique chunks, sorted by RRF score,
        with both dense_score and sparse_score preserved.
        """
        # Build a dict keyed by chunk_id for deduplication
        chunk_map: dict[int, dict] = {}
        rrf_scores: dict[int, float] = {}

        def _update(results: list[dict], list_name: str):
            for rank, chunk in enumerate(results):
                cid = chunk["chunk_id"]
                if cid not in chunk_map:
                    chunk_map[cid] = chunk
                    rrf_scores[cid] = 0.0
                # Add 1/(k + rank+1) for this retriever's contribution
                # rank+1 because rank is 0-indexed but RRF uses 1-indexed
                rrf_scores[cid] += 1.0 / (k + rank + 1)

        _update(dense_results,  "dense")
        _update(sparse_results, "sparse")

        # Sort by RRF score descending
        sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)

        merged = []
        for cid in sorted_ids:
            chunk = chunk_map[cid].copy()
            chunk["rrf_score"] = round(rrf_scores[cid], 6)
            merged.append(chunk)

        return merged


    # ──────────────────────────────────────────────────────────
    #  Cross-Encoder Reranking
    #
    #  WHY RERANK?
    #  Embedding similarity (bi-encoder) embeds query and document
    #  SEPARATELY and compares vectors. Fast, but less accurate.
    #
    #  A cross-encoder processes (query + document) TOGETHER through
    #  BERT's attention layers, so the model explicitly attends to
    #  interactions between query words and document words.
    #  This gives much better relevance judgements.
    #
    #  Trade-off: cross-encoders are slow — we only run them on the
    #  top-20 candidates (not all 10,000+ chunks).
    # ──────────────────────────────────────────────────────────

    def _rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        """
        Score each (query, chunk_text) pair with the cross-encoder.
        Return the top_k highest-scoring chunks.
        """
        if not candidates:
            return []

        # Build input pairs for the cross-encoder
        # Format: list of [query, document_text]
        pairs = [[query, c["text"]] for c in candidates]

        # predict() returns raw logit scores (higher = more relevant)
        scores = self.reranker.predict(pairs)

        # Attach rerank score to each candidate
        for chunk, score in zip(candidates, scores):
            chunk["rerank_score"] = round(float(score), 4)

        # Sort by rerank score descending and take top_k
        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]


    # ──────────────────────────────────────────────────────────
    #  PUBLIC: retrieve()
    #  The single method you call from rag_pipeline.py
    # ──────────────────────────────────────────────────────────

    def retrieve(self, query: str) -> list[dict]:
        """
        Full retrieval pipeline for a single query.

        1. Dense search  → DENSE_TOP_K results
        2. Sparse BM25   → SPARSE_TOP_K results
        3. RRF fusion    → merged & ranked
        4. Rerank top-20 with cross-encoder
        5. Return FINAL_TOP_K chunks

        Returns:
            List of up to FINAL_TOP_K chunk dicts, each containing:
            {text, source, page, chunk_id, dense_score, sparse_score,
             rrf_score, rerank_score}
        """
        # Step 1 & 2: parallel retrieval
        dense_results  = self._dense_search(query, DENSE_TOP_K)
        sparse_results = self._sparse_search(query, SPARSE_TOP_K)

        # Step 3: merge with RRF
        # We take up to 20 for the reranker to work with
        fused = self._reciprocal_rank_fusion(dense_results, sparse_results)
        candidates = fused[:20]

        # Step 4: rerank with cross-encoder
        final_chunks = self._rerank(query, candidates, FINAL_TOP_K)

        return final_chunks
