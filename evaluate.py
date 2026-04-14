# ═══════════════════════════════════════════════════════════════
#  evaluate.py  —  Automatic RAG Quality Evaluation using RAGAS
#
#  WHAT IS RAGAS?
#  RAGAS (Retrieval Augmented Generation Assessment) is an open-source
#  framework that evaluates your RAG pipeline WITHOUT needing humans
#  to manually check answers. It uses LLMs to score your system.
#
#  THE 4 METRICS IT MEASURES:
#
#  1. FAITHFULNESS (0.0 – 1.0)
#     "Does the answer contain ONLY claims supported by the context?"
#     Score 1.0 = every claim in the answer is found in the retrieved chunks.
#     Score 0.5 = half the claims are hallucinated.
#     WHY IT MATTERS: For GST, a wrong rate or wrong deadline is harmful.
#
#  2. ANSWER RELEVANCY (0.0 – 1.0)
#     "Does the answer actually address what was asked?"
#     Score 1.0 = answer directly answers the question.
#     Score 0.3 = answer talks around the topic but doesn't answer.
#
#  3. CONTEXT PRECISION (0.0 – 1.0)
#     "Are the TOP retrieved chunks the most relevant ones?"
#     High precision = most relevant chunks appear at position 1, 2, 3.
#     Low precision = relevant chunk is buried at position 8.
#
#  4. CONTEXT RECALL (0.0 – 1.0)
#     "Did we retrieve ALL the information needed to answer?"
#     Requires a ground_truth answer to compare against.
#     Score 1.0 = all facts in the ground truth were found in context.
#
#  HOW TO USE:
#    python evaluate.py
#  Output: a table of scores printed to terminal + saved to eval_results.csv
#
#  IMPRESSING BOOKXPERT:
#  Nobody in an internship assignment runs a formal RAG eval.
#  Show this scorecard in your video and README — it's a massive differentiator.
# ═══════════════════════════════════════════════════════════════

import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


# ──────────────────────────────────────────────────────────────
#  TEST DATASET
#
#  This is a set of (question, ground_truth_answer) pairs
#  covering different GST topics.
#
#  ground_truth = the correct answer you expect from your documents.
#  Edit these to match YOUR specific documents!
#  Add more pairs for a more robust evaluation.
# ──────────────────────────────────────────────────────────────

TEST_QUESTIONS = [
    {
        "question":     "What is the GST rate applicable on residential apartments?",
        "ground_truth": "GST is charged at 1% (affordable housing) or 5% (other residential) on under-construction properties. Completed properties are exempt from GST."
    },
    {
        "question":     "What is Input Tax Credit and who is eligible to claim it?",
        "ground_truth": "Input Tax Credit (ITC) allows GST-registered businesses to deduct the tax paid on inputs (purchases) from the tax payable on outputs (sales). Eligibility requires a valid tax invoice, actual receipt of goods/services, and the supplier having filed their returns."
    },
    {
        "question":     "What is the due date for filing GSTR-1 for monthly filers?",
        "ground_truth": "GSTR-1 must be filed by the 11th of the following month for taxpayers with turnover exceeding Rs. 1.5 crore."
    },
    {
        "question":     "What are the GST rates for gold and gold jewellery?",
        "ground_truth": "Gold attracts GST at 3%, and making charges on gold jewellery attract 5% GST."
    },
    {
        "question":     "Can a business claim ITC on motor vehicles?",
        "ground_truth": "ITC on motor vehicles is blocked under Section 17(5) unless the vehicle is used for specific purposes like transportation of goods, providing taxi services, or driver training."
    },
    {
        "question":     "What is the composition scheme in GST?",
        "ground_truth": "The Composition Scheme is for small taxpayers with turnover up to Rs. 1.5 crore. They pay a flat rate (1% for traders, 2% for manufacturers, 5% for restaurants) and file quarterly returns, but cannot issue tax invoices or claim ITC."
    },
    {
        "question":     "What is the penalty for late filing of GST returns?",
        "ground_truth": "Late fee for GSTR-3B is Rs. 50 per day (Rs. 20 per day for nil returns), subject to a maximum of Rs. 5,000."
    },
    # This question should NOT be in your documents → tests the "don't know" fallback
    {
        "question":     "What is the GST rate on cryptocurrency trading in 2025?",
        "ground_truth": "NOT_IN_DOCUMENTS"
    },
]


# ──────────────────────────────────────────────────────────────
#  Run evaluation
# ──────────────────────────────────────────────────────────────

def run_evaluation():
    """
    For each test question:
    1. Run our RAG pipeline to get an answer + retrieved chunks
    2. Format into RAGAS's expected dataset structure
    3. Compute scores
    4. Print a scorecard and save to CSV
    """
    print("=" * 65)
    print("  RAGAS Evaluation — GST RAG Bot")
    print("=" * 65)

    # ── Load pipeline ─────────────────────────────────────────
    print("\n📦 Loading RAG pipeline...")
    from rag_pipeline import RAGPipeline
    pipeline = RAGPipeline()

    # ── Collect answers ───────────────────────────────────────
    print(f"\n🔄 Running {len(TEST_QUESTIONS)} test questions...")

    eval_records = []
    for i, item in enumerate(TEST_QUESTIONS, start=1):
        q = item["question"]
        gt = item["ground_truth"]
        print(f"\n[{i}/{len(TEST_QUESTIONS)}] {q[:70]}...")

        # Get answer from our pipeline
        answer, chunks = pipeline.chat(q)

        # Extract contexts (the chunk texts passed to the LLM)
        contexts = [c["text"] for c in chunks]

        eval_records.append({
            "question":  q,
            "answer":    answer,
            "contexts":  contexts,
            "ground_truth": gt
        })

        # Reset pipeline between questions (clean slate)
        pipeline.reset()

    # ── RAGAS Evaluation ──────────────────────────────────────
    print("\n\n📊 Computing RAGAS metrics...")
    print("   (This uses LLM calls — may take 2-5 minutes)\n")

    try:
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,          # are claims in answer supported by context?
            answer_relevancy,      # does answer address the question?
            context_precision,     # are top chunks the most relevant?
            context_recall         # did we retrieve all needed info?
        )
        from datasets import Dataset

        # RAGAS expects a HuggingFace Dataset with these exact column names
        dataset = Dataset.from_list([
            {
                "question":     r["question"],
                "answer":       r["answer"],
                "contexts":     r["contexts"],       # list of strings
                "ground_truth": r["ground_truth"]
            }
            for r in eval_records
        ])

        # Run all 4 metrics. RAGAS uses GPT-4 by default for LLM-based metrics.
        # You can configure it to use other models too.
        results = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall
            ]
        )

        # ── Print Results ─────────────────────────────────────
        print("\n" + "=" * 65)
        print("  RAGAS SCORECARD")
        print("=" * 65)
        print(f"  Faithfulness:      {results['faithfulness']:.3f}  (hallucination-free score)")
        print(f"  Answer Relevancy:  {results['answer_relevancy']:.3f}  (answers the question)")
        print(f"  Context Precision: {results['context_precision']:.3f}  (retrieval quality - top-k)")
        print(f"  Context Recall:    {results['context_recall']:.3f}  (retrieval completeness)")
        print("=" * 65)

        # Compute overall average
        avg = (
            results['faithfulness'] +
            results['answer_relevancy'] +
            results['context_precision'] +
            results['context_recall']
        ) / 4
        print(f"  OVERALL AVERAGE:   {avg:.3f}")
        print("=" * 65)

        # ── Save per-question breakdown to CSV ────────────────
        df = results.to_pandas()
        df["question"] = [r["question"] for r in eval_records]
        df.to_csv("eval_results.csv", index=False)
        print("\n✅ Per-question breakdown saved to eval_results.csv")

    except ImportError:
        print("⚠️  RAGAS not installed. Run: pip install ragas datasets")
        print("   Printing raw answers instead:\n")
        _print_raw_results(eval_records)

    except Exception as e:
        print(f"⚠️  RAGAS evaluation failed: {e}")
        print("   Printing raw answers instead:\n")
        _print_raw_results(eval_records)


def _print_raw_results(eval_records: list[dict]):
    """Fallback: print Q&A pairs when RAGAS isn't available."""
    for i, r in enumerate(eval_records, start=1):
        print(f"Q{i}: {r['question']}")
        print(f"A:   {r['answer'][:300]}...")
        print(f"Contexts used: {len(r['contexts'])}")
        print("-" * 60)


if __name__ == "__main__":
    run_evaluation()
