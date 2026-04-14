
import subprocess
import sys
from pathlib import Path

import streamlit as st

from config import VECTOR_STORE_DIR, BM25_INDEX_PATH


st.set_page_config(
    page_title  = "GST Knowledge Assistant",
    page_icon   = "📋",
    layout      = "wide",       
    initial_sidebar_state = "expanded"
)



def index_exists() -> bool:
    """
    Returns True if both the ChromaDB folder and BM25 pickle exist.
    If either is missing, we haven't ingested yet.
    """
    chroma_ok = VECTOR_STORE_DIR.exists() and any(VECTOR_STORE_DIR.iterdir())
    bm25_ok   = BM25_INDEX_PATH.exists()
    return chroma_ok and bm25_ok


@st.cache_resource(show_spinner="Loading RAG pipeline...")
def load_pipeline():
    """
    Loads and caches the full RAG pipeline.
    Called once per Streamlit session.
    """
    from rag_pipeline import RAGPipeline
    return RAGPipeline()


def init_session_state():
    if "messages" not in st.session_state:
        
        st.session_state.messages = [
            {
                "role":    "assistant",
                "content": (
                    "👋 Hello! I'm your GST Knowledge Assistant powered by Mistral.\n\n"
                    "I can answer questions about GST rules, rates, filing procedures, "
                    "ITC eligibility, and more — based on the documents in your knowledge base.\n\n"
                    "**Try asking:**\n"
                    "- What is the GST rate on residential property?\n"
                    "- How do I claim Input Tax Credit?\n"
                    "- What is the deadline for filing GSTR-1?"
                ),
                "sources": []
            }
        ]
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None

def render_sidebar():
    with st.sidebar:
        st.title("⚙️ Controls")
        st.markdown("---")

        # ── Index Status ──────────────────────────────────────
        st.subheader("GST Knowledge Base")
        if index_exists():
            st.success("✅ Index is ready")
        else:
            st.warning("⚠️ Index not built yet")

        # ── Build / Rebuild Index ─────────────────────────────
        st.markdown("**Build or refresh the index:**")
        st.caption("Run this once after adding/changing documents in /data")

        if st.button("🔄 Run Ingestion", use_container_width=True):
            with st.spinner("Ingesting documents... (may take 2-5 minutes)"):
                # Run ingest.py as a subprocess so its stdout streams to terminal
                result = subprocess.run(
                    [sys.executable, "ingest.py"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8"
                )
                
            if result.returncode == 0:
                st.success("✅ Ingestion complete!")
                # Clear cached pipeline so it reloads with fresh index
                st.cache_resource.clear()
                st.session_state.pipeline = None
                st.rerun()
            else:
                st.error(f"❌ Ingestion failed:\n{result.stderr}")

        st.markdown("---")

        # ── Pipeline Architecture Info ────────────────────────

        st.markdown("---")

        # ── Clear Chat ────────────────────────────────────────
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            if st.session_state.pipeline:
                st.session_state.pipeline.reset()   # clear LLM memory too
            st.rerun()

        st.markdown("---")
       


def render_messages():
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            # Display the main answer text
            st.markdown(msg["content"])

            # Display source citations if this message has them
            if msg.get("sources"):
                with st.expander(f"📎 Sources ({len(msg['sources'])} chunks retrieved)", expanded=False):
                    for i, chunk in enumerate(msg["sources"], start=1):
                        # Show file name, page, and the actual chunk text
                        st.markdown(
                            f"**Source {i}** — `{chunk['source']}` | "
                            f"Page **{chunk['page']}** | "
                            f"Rerank score: `{chunk.get('rerank_score', 'N/A')}`"
                        )
                        # Show chunk text in a scrollable grey box
                        st.text_area(
                            label       = "",
                            value       = chunk["text"],
                            height      = 120,
                            disabled    = True,
                            key         = f"chunk_{id(chunk)}_{i}"
                        )
                        if i < len(msg["sources"]):
                            st.divider()


# ──────────────────────────────────────────────────────────────
#  Handle User Input
#  Called when the user submits a message in the chat box
# ──────────────────────────────────────────────────────────────

def handle_user_input(user_input: str):
    """
    1. Add user message to display history
    2. Check that index exists
    3. Load pipeline (cached after first call)
    4. Run the RAG pipeline → get answer + sources
    5. Add assistant response to display history
    """

    # Append user's message to chat display
    st.session_state.messages.append({
        "role":    "user",
        "content": user_input,
        "sources": []
    })

    # Immediately render user bubble
    with st.chat_message("user"):
        st.markdown(user_input)

    # ── Guard: require index ──────────────────────────────────
    if not index_exists():
        with st.chat_message("assistant"):
            st.error(
                "The knowledge base index hasn't been built yet. "
                "Click **Run Ingestion** in the sidebar first."
            )
        return

    # ── Load pipeline (cached) ────────────────────────────────
    if st.session_state.pipeline is None:
        st.session_state.pipeline = load_pipeline()

    pipeline = st.session_state.pipeline

    # ── Run RAG ──────────────────────────────────────────────
    with st.chat_message("assistant"):
        # Show a spinner while Mistral is thinking
        with st.spinner("🔍 Searching knowledge base & generating answer..."):
            try:
                answer, source_chunks = pipeline.chat(user_input)
            except Exception as e:
                answer = f"❌ An error occurred: {str(e)}"
                source_chunks = []

        # Stream-style display: write answer
        st.markdown(answer)

        # Show sources in an expander below the answer
        if source_chunks:
            with st.expander(f"📎 Sources ({len(source_chunks)} chunks used)", expanded=True):
                for i, chunk in enumerate(source_chunks, start=1):
                    st.markdown(
                        f"**Source {i}** — `{chunk['source']}` | "
                        f"Page **{chunk['page']}** | "
                        f"Rerank: `{chunk.get('rerank_score', 'N/A')}`"
                    )
                    st.text_area(
                        label    = "",
                        value    = chunk["text"],
                        height   = 100,
                        disabled = True,
                        key      = f"new_chunk_{i}_{hash(chunk['text'])}"
                    )
                    if i < len(source_chunks):
                        st.divider()

    # ── Save to session state for future rerenders ────────────
    st.session_state.messages.append({
        "role":    "assistant",
        "content": answer,
        "sources": source_chunks
    })


# ──────────────────────────────────────────────────────────────
#  Main App Entry Point
# ──────────────────────────────────────────────────────────────

def main():
    # Initialise session state (runs on every rerender but is idempotent)
    init_session_state()

    # Render sidebar controls
    render_sidebar()

    # Main content area
    st.title("📋 GST Knowledge Assistant")
    st.caption("Powered by Mistral-7B · Hybrid RAG · Grounded Answers")
    st.markdown("---")

    # Display all previous messages
    render_messages()

    # ── Chat Input ────────────────────────────────────────────
    # st.chat_input stays pinned to the bottom of the page
    # It returns the user's text when they press Enter, else None
    user_input = st.chat_input("Ask a GST question...")

    if user_input and user_input.strip():
        handle_user_input(user_input.strip())


if __name__ == "__main__":
    main()
