# ═══════════════════════════════════════════════════════════════
#  rag_pipeline.py  —  Step 3: Answer Generation
#
#  ADVANCED GEN AI FEATURES IN THIS FILE:
#
#  1. Multi-Query Expansion
#     Mistral rewrites your query 3 different ways so retrieval
#     covers more angles. Helps when the user's phrasing doesn't
#     match the document's language.
#
#  2. Grounded Answer Generation
#     Mistral is EXPLICITLY instructed: "Only answer from the
#     provided context. If the answer isn't there, say so."
#     This prevents hallucination (making up GST rules).
#
#  3. Self-Grounding Check (Self-RAG)
#     After generating an answer, we ask Mistral a second time:
#     "Is this answer fully supported by the context?"
#     If not → we return a fallback "not found" message.
#
#  4. Source Citations
#     Every answer includes which file and page number the
#     information came from — critical for GST legal accuracy.
#
#  5. Rolling Conversation Memory
#     Keeps last N turns verbatim. Older turns are summarised
#     by Mistral to save context window space.
# ═══════════════════════════════════════════════════════════════

import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

from retriever import HybridRetriever
from config import (
    LLM_MODEL, MAX_NEW_TOKENS, TEMPERATURE,
    MEMORY_WINDOW, SUMMARIZE_AFTER
)

# Load HF_TOKEN from .env file
# python-dotenv reads the .env file and sets environment variables
load_dotenv()


# ──────────────────────────────────────────────────────────────
#  LLM Client Setup
#
#  InferenceClient talks to HuggingFace's serverless inference API.
#  With your $9 Pro subscription you get:
#  - Access to Mistral-7B, Mixtral-8x7B, and more
#  - Higher rate limits than the free tier
#  - chat_completion() follows the OpenAI message format
# ──────────────────────────────────────────────────────────────

def get_llm_client() -> InferenceClient:
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN not found. Make sure your .env file has HF_TOKEN=your_token")
    return InferenceClient(token=hf_token)


def call_mistral(client: InferenceClient, system_prompt: str, user_message: str) -> str:
    """
    Single call to Mistral via HuggingFace Inference API.

    The messages format follows the OpenAI Chat Completions standard:
    - "system": instructions for the model's behaviour
    - "user":   the actual question / input
    - "assistant": (used in multi-turn to include prior answers)

    Temperature=0.1 → very deterministic → good for factual GST answers.
    """
    response = client.chat_completion(
        model=LLM_MODEL,
        messages=[
            {"role": "system",  "content": system_prompt},
            {"role": "user",    "content": user_message}
        ],
        max_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE
    )
    # response.choices[0].message.content holds the text output
    return response.choices[0].message.content.strip()


# ──────────────────────────────────────────────────────────────
#  FEATURE 1: Multi-Query Expansion
#
#  WHY?
#  A user might ask: "Can I claim ITC on capital goods?"
#  The document might say: "Input Tax Credit is available for
#  capital assets under Section 16."
#  The word mismatch ("claim" vs "available", "goods" vs "assets")
#  can cause a basic RAG to miss this chunk.
#
#  Solution: Generate 3 paraphrases of the query and retrieve
#  for ALL of them, then deduplicate. This dramatically improves
#  recall (finding all relevant chunks).
# ──────────────────────────────────────────────────────────────

def rewrite_query(client: InferenceClient, original_query: str) -> list[str]:
    """
    Use Mistral to generate 3 alternative phrasings of the user's query.
    Returns the original + 3 rewrites = 4 queries total.
    """
    system = (
        "You are an expert at query reformulation for a GST (Indian tax) document search system. "
        "Given a user question, generate 3 alternative phrasings that:\n"
        "1. Use different vocabulary but ask the same thing\n"
        "2. Include relevant GST-specific terminology\n"
        "3. Vary from broad to specific\n\n"
        "Output ONLY the 3 queries, one per line. No numbering, no explanation."
    )

    rewrites_text = call_mistral(client, system, original_query)

    # Parse: split on newlines, strip empty lines
    rewrites = [line.strip() for line in rewrites_text.split('\n') if line.strip()][:3]

    # Always include the original query — never drop the user's exact intent
    all_queries = [original_query] + rewrites
    return all_queries


# ──────────────────────────────────────────────────────────────
#  FEATURE 2 & 3: Answer Generation + Self-Grounding Check
#
#  GROUNDING: We tell Mistral explicitly to ONLY use the provided
#  context chunks. If the answer isn't in the context, Mistral
#  must say "I don't have enough information" instead of guessing.
#
#  SELF-RAG: After generating the answer, we run a second LLM call
#  to verify: "Is every claim in this answer supported by the
#  context?" If the answer is "No", we reject the generated answer
#  and return a safe fallback response.
#
#  WHY IS THIS CRITICAL FOR GST?
#  Hallucinated GST advice (wrong tax rates, wrong deadlines) could
#  cause real financial harm. Grounding + self-check prevents this.
# ──────────────────────────────────────────────────────────────

def generate_answer(
    client:    InferenceClient,
    query:     str,
    chunks:    list[dict],
    history:   str = ""
) -> tuple[str, list[dict]]:
    """
    Given a query and retrieved context chunks, generate a grounded answer.

    Returns:
        (answer_text: str, used_chunks: list[dict])
        used_chunks = the chunks that were passed as context (for citation display)
    """
    # ── Build context string ──────────────────────────────────
    # Format each chunk with its source citation header
    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        header = f"[Source {i}: {chunk['source']}, Page {chunk['page']}]"
        context_parts.append(f"{header}\n{chunk['text']}")
    context_str = "\n\n---\n\n".join(context_parts)

    # ── System prompt ─────────────────────────────────────────
    # This is the most important prompt — it defines behaviour.
    system_prompt = """You are a precise GST (Goods and Services Tax) expert assistant for India.
You answer questions ONLY based on the provided context from official GST documents.

STRICT RULES:
1. ONLY use information from the provided context sections.
2. If the answer is NOT in the context, say exactly: "I don't have sufficient information in the provided documents to answer this question accurately."
3. ALWAYS cite your source at the end using: [Source: filename, Page X]
4. If the answer spans multiple sources, cite all of them.
5. Do NOT make up tax rates, deadlines, or legal interpretations.
6. Be precise with numbers — a wrong tax rate is worse than no answer.

Format your response as:
ANSWER: <your detailed answer>
SOURCES: <list of sources used>"""

    # ── User message ──────────────────────────────────────────
    # Include conversation history if available (for follow-up questions)
    history_section = f"\n\nCONVERSATION HISTORY:\n{history}\n" if history else ""

    user_message = f"""CONTEXT FROM GST DOCUMENTS:
{context_str}
{history_section}
QUESTION: {query}"""

    # ── Generate answer ───────────────────────────────────────
    raw_answer = call_mistral(client, system_prompt, user_message)

    # ── Self-Grounding Check ──────────────────────────────────
    # Second LLM call to verify the answer doesn't contain hallucinations.
    # This is the Self-RAG technique.
    is_grounded = _check_groundedness(client, query, context_str, raw_answer)

    if not is_grounded:
        # The answer contained claims not supported by context → reject it
        safe_answer = (
            "⚠️ I couldn't generate a reliably grounded answer for this question. "
            "The retrieved context may not fully cover this topic. "
            "Please consult the official GST portal (gst.gov.in) for authoritative information."
        )
        return safe_answer, chunks

    return raw_answer, chunks


def _check_groundedness(
    client:  InferenceClient,
    query:   str,
    context: str,
    answer:  str
) -> bool:
    """
    Self-RAG: Ask Mistral whether the generated answer is fully
    supported by the retrieved context.

    Returns True if grounded, False if the answer contains claims
    not found in the context.
    """
    system = (
        "You are a fact-checking assistant. "
        "Your job is to verify whether an answer is FULLY supported by the given context.\n\n"
        "Respond with ONLY one word: 'GROUNDED' or 'HALLUCINATED'.\n"
        "GROUNDED = every claim in the answer appears in the context.\n"
        "HALLUCINATED = the answer contains claims NOT in the context.\n"
        "If the answer says 'I don't have information', always respond GROUNDED."
    )

    user_message = f"""CONTEXT:
{context[:3000]}

QUESTION: {query}

ANSWER TO VERIFY:
{answer}"""

    verdict = call_mistral(client, system, user_message).strip().upper()

    # Accept GROUNDED, reject anything else (HALLUCINATED or unexpected output)
    return verdict.startswith("GROUNDED")


# ──────────────────────────────────────────────────────────────
#  FEATURE 5: Conversation Memory with Summarisation
#
#  PROBLEM: Maintaining full chat history blows up the context window.
#  Mistral-7B has ~8192 token context. 10 long Q&A turns could fill it.
#
#  SOLUTION:
#  - Keep the last MEMORY_WINDOW (4) turns verbatim
#  - When history grows beyond SUMMARIZE_AFTER (6) turns,
#    summarise the older part using Mistral
#  - Pass [summary + recent turns] to the answer generation prompt
#
#  This gives the model knowledge of the conversation arc without
#  wasting tokens on old verbatim exchanges.
# ──────────────────────────────────────────────────────────────

def summarise_history(client: InferenceClient, old_turns: list[dict]) -> str:
    """
    Compress a list of old Q&A turns into a single summary paragraph.
    Called only when history exceeds SUMMARIZE_AFTER turns.

    old_turns format: [{"role": "user"/"assistant", "content": "..."}, ...]
    """
    turns_text = "\n".join(
        f"{t['role'].upper()}: {t['content']}" for t in old_turns
    )
    system = (
        "Summarise the following conversation between a user and a GST assistant. "
        "Capture: key topics discussed, any specific sections/provisions mentioned, "
        "and conclusions reached. Be concise — 3 to 5 sentences max."
    )
    summary = call_mistral(client, system, turns_text)
    return f"[Earlier conversation summary]: {summary}"


def format_history_for_prompt(history: list[dict]) -> str:
    """
    Converts conversation history list into a compact string
    for inclusion in the LLM prompt.
    """
    if not history:
        return ""
    parts = []
    for turn in history:
        role = "User" if turn["role"] == "user" else "Assistant"
        parts.append(f"{role}: {turn['content']}")
    return "\n".join(parts)


# ──────────────────────────────────────────────────────────────
#  RAGPipeline  —  Main class used by app.py
# ──────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Wraps retrieval + generation into one clean interface.
    Maintains conversation history internally.

    Usage:
        pipeline = RAGPipeline()
        answer, sources = pipeline.chat("What is the GST rate on gold?")
    """

    def __init__(self):
        print("🚀 Initialising RAG Pipeline...")
        self.retriever = HybridRetriever()           # loads ChromaDB + BM25
        self.client    = get_llm_client()            # HuggingFace Inference API
        self.history: list[dict] = []               # full conversation history
        self.summary: str = ""                      # rolling summary of old turns
        print("✅ Pipeline ready\n")


    def chat(self, user_query: str) -> tuple[str, list[dict]]:
        """
        Process one user turn:
        1. Expand query into multiple phrasings
        2. Retrieve chunks for each phrasing, deduplicate
        3. Generate grounded answer with memory context
        4. Update history / summarise if needed

        Returns:
            (answer_text, source_chunks)
        """

        # ── STEP 1: Multi-Query Expansion ─────────────────────
        # Generate 3 alternative phrasings + the original
        all_queries = rewrite_query(self.client, user_query)

        # ── STEP 2: Multi-Query Retrieval + Deduplication ─────
        # Retrieve chunks for each query variant, then deduplicate
        # by chunk_id to avoid passing the same chunk twice.
        seen_ids: set[int] = set()
        all_chunks: list[dict] = []

        for query_variant in all_queries:
            retrieved = self.retriever.retrieve(query_variant)
            for chunk in retrieved:
                if chunk["chunk_id"] not in seen_ids:
                    seen_ids.add(chunk["chunk_id"])
                    all_chunks.append(chunk)

        # Re-sort by rerank_score and keep top FINAL_TOP_K
        # (deduplication may have mixed orderings from different queries)
        all_chunks.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        top_chunks = all_chunks[:5]   # final 5 for LLM context

        # ── STEP 3: Build History Context ─────────────────────
        history_text = self.summary  # rolling summary of old turns
        if self.history:
            recent_text = format_history_for_prompt(
                self.history[-MEMORY_WINDOW * 2:]   # last N Q&A pairs
            )
            history_text = (history_text + "\n" + recent_text).strip()

        # ── STEP 4: Generate Grounded Answer ──────────────────
        answer, used_chunks = generate_answer(
            self.client,
            user_query,
            top_chunks,
            history=history_text
        )

        # ── STEP 5: Update Conversation History ───────────────
        self.history.append({"role": "user",      "content": user_query})
        self.history.append({"role": "assistant", "content": answer})

        # ── STEP 6: Summarise old history if too long ─────────
        # SUMMARIZE_AFTER*2 because each turn = 2 entries (user + assistant)
        if len(self.history) > SUMMARIZE_AFTER * 2:
            # Summarise everything except the last MEMORY_WINDOW pairs
            old_turns = self.history[:-(MEMORY_WINDOW * 2)]
            self.summary = summarise_history(self.client, old_turns)
            # Keep only recent turns in verbatim history
            self.history = self.history[-(MEMORY_WINDOW * 2):]

        return answer, used_chunks


    def reset(self):
        """Clear conversation history (start a new session)."""
        self.history = []
        self.summary = ""
