"""
RAG System - RETRIEVAL + RERANKER ONLY (No Gemini)

Shows top-5 most relevant chunks with reranker scores.
No answer generation, no LLM evaluation - pure retrieval analysis.
"""

import os
import sys
import json
import requests
from typing import List, Dict, Any
from dataclasses import dataclass
import pandas as pd
from pathlib import Path

# Install dependencies if needed
try:
    from sentence_transformers import CrossEncoder
    from qdrant_client import QdrantClient
except ImportError:
    import subprocess
    print("Installing required packages...")
    subprocess.check_call([sys.executable, "-m", "pip", "install",
                          "sentence-transformers", "qdrant-client", "-q"])
    from sentence_transformers import CrossEncoder
    from qdrant_client import QdrantClient

# ══════════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════════

# Qdrant & Ollama
QDRANT_HOST      = "localhost"
QDRANT_PORT      = 6333
COLLECTION_NAME  = "pdf_documents"
OLLAMA_BASE_URL  = "http://localhost:11434"
EMBEDDING_MODEL  = "nomic-embed-text"

# Reranker models
RERANKER_MODELS = {
    "ms-marco-mini": "cross-encoder/ms-marco-MiniLM-L-6-v2",      # Fast (80MB) - web passages
    "ms-marco-base": "cross-encoder/ms-marco-MiniLM-L-12-v2",     # Better (120MB) - web passages
    "bge-reranker": "BAAI/bge-reranker-base",                     # Best (278MB) - multilingual, academic
    "bge-reranker-large": "BAAI/bge-reranker-large",              # Largest (560MB) - best quality
}

# Use BGE reranker by default (better for academic papers than MS MARCO)
RERANKER_MODEL = RERANKER_MODELS["bge-reranker"]

# Bibliography filter - expanded
JUNK_PATTERNS = [
    "arXiv preprint", "et al.", "Proceedings of", "Conference on",
    "doi:", "ISBN", "pp.", "vol.", "https://",
    "[1]", "[2]", "[3]", "[4]", "[5]", "[6]", "[7]", "[8]", "[9]",
    "In Advances in", "ACM SIGIR", "ICLR", "NeurIPS", "EMNLP",
    "Association for Computational Linguistics",
    "arXiv:", "pages", "Transactions of",
]

def is_junk_chunk(text: str, threshold: int = 4) -> bool:
    """Check if chunk is likely bibliography/references"""
    junk_count = sum(1 for pat in JUNK_PATTERNS if pat in text)

    # Also check for patterns like "Author Name. Title. Year"
    lines = text.split('\n')
    citation_lines = sum(1 for line in lines if '.' in line and any(year in line for year in ['2020', '2021', '2022', '2023', '2024', '2025']))

    return junk_count >= threshold or citation_lines > 3


# ══════════════════════════════════════════════════════════════════════════════
# Components
# ══════════════════════════════════════════════════════════════════════════════

class Embedder:
    """Ollama embedding wrapper"""

    def embed(self, text: str) -> List[float]:
        r = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": EMBEDDING_MODEL, "prompt": text},
            timeout=30
        )
        r.raise_for_status()
        return r.json()["embedding"]


class Retriever:
    """Vector search with optional reranking"""

    def __init__(self, use_reranker: bool = True):
        self.qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        self.embedder = Embedder()
        self.use_reranker = use_reranker

        if use_reranker:
            print(f"Loading reranker: {RERANKER_MODEL}...")
            self.reranker = CrossEncoder(RERANKER_MODEL)
            print("✓ Reranker loaded\n")
        else:
            self.reranker = None

    def retrieve(self, query: str, top_k: int = 5, rerank_top_k: int = 20) -> List[Dict[str, Any]]:
        """Retrieve and optionally rerank chunks"""
        vec = self.embedder.embed(query)

        # Initial retrieval
        fetch_k = rerank_top_k if self.use_reranker else top_k * 3

        hits = None
        if hasattr(self.qdrant, "query_points"):
            try:
                hits = self.qdrant.query_points(
                    collection_name=COLLECTION_NAME,
                    query=vec, limit=fetch_k
                ).points
            except:
                pass

        if hits is None:
            hits = self.qdrant.search(
                collection_name=COLLECTION_NAME,
                query_vector=vec, limit=fetch_k
            )

        # Parse and filter
        chunks = []
        for h in hits:
            p = h.payload
            text = p.get("text", "")

            # Skip bibliography with improved detection
            if is_junk_chunk(text):
                continue

            chunks.append({
                "text": text,
                "source": p.get("source") or p.get("metadata", {}).get("source", "unknown"),
                "score": getattr(h, "score", 1.0),
                "chunk_index": p.get("chunk_index", 0)
            })

        # Rerank if enabled
        if self.use_reranker and self.reranker and len(chunks) > 0:
            pairs = [[query, c["text"]] for c in chunks]
            rerank_scores = self.reranker.predict(pairs)

            # Check if all reranker scores are negative (model confusion)
            all_negative = all(s < 0 for s in rerank_scores)

            if all_negative:
                print("⚠️  Reranker gave all negative scores - using embedding similarity instead")
                # Keep original embedding scores
                pass
            else:
                # Use reranker scores
                for chunk, score in zip(chunks, rerank_scores):
                    chunk["rerank_score"] = float(score)
                    chunk["original_score"] = chunk["score"]
                    chunk["score"] = float(score)

                chunks.sort(key=lambda x: x["score"], reverse=True)

        return chunks[:top_k]


# ══════════════════════════════════════════════════════════════════════════════
# Live Demo (Retrieval Only)
# ══════════════════════════════════════════════════════════════════════════════

def live_demo_with_ground_truth(use_reranker: bool = True):
    """
    Live demo that checks against ground truth sources
    Shows if the system retrieved from the correct PDF
    """

    # Load QA pairs with ground truth
    if not os.path.exists("qa_pairs.csv"):
        print("❌ qa_pairs.csv not found")
        return

    qa = pd.read_csv("qa_pairs.csv")[["id", "question", "answer"]].dropna()

    # Load source mapping
    source_map = {}
    if os.path.exists("qa_source_mapping.csv"):
        mapping_df = pd.read_csv("qa_source_mapping.csv")
        source_map = dict(zip(mapping_df["id"], mapping_df["source"]))
        print(f"✓ Loaded source mapping for {len(source_map)} questions\n")

    retriever = Retriever(use_reranker=use_reranker)

    print("="*70)
    print("  RAG DEMO WITH GROUND TRUTH VERIFICATION")
    print(f"  Reranker: {RERANKER_MODEL if use_reranker else 'DISABLED'}")
    print("="*70)
    print("  Enter a question number (1-60) or type your own question")
    print("  Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break

        # Check if it's a question number
        question = None
        ground_truth = None
        correct_source = None

        if user_input.isdigit():
            q_num = int(user_input)
            if 1 <= q_num <= len(qa):
                row = qa.iloc[q_num - 1]
                question = row["question"]
                ground_truth = row["answer"]
                correct_source = source_map.get(row["id"])
                print(f"\n[Q{q_num}] {question}\n")
            else:
                print(f"Invalid number. Enter 1-{len(qa)}")
                continue
        else:
            question = user_input

        # Retrieve
        chunks = retriever.retrieve(question, top_k=5)

        if not chunks:
            print("❌ No relevant chunks found.\n")
            continue

        # Check source accuracy if we have ground truth
        retrieved_sources = [extract_source_filename(c["source"]) for c in chunks]
        top_source = retrieved_sources[0]

        if correct_source:
            correct_filename = extract_source_filename(correct_source)
            source_match = correct_filename in retrieved_sources
            top_match = correct_filename == top_source

            print("="*70)
            print("SOURCE VERIFICATION")
            print("="*70)
            print(f"  Correct source: {correct_filename}")
            print(f"  Top retrieved:  {top_source}")
            if top_match:
                print(f"  Status: ✅ CORRECT - Retrieved from right PDF!")
            elif source_match:
                print(f"  Status: 🟡 PARTIAL - Correct PDF in top-5 but not #1")
            else:
                print(f"  Status: ❌ WRONG - Correct PDF not in top-5")
            print()

        # Display ground truth if available
        if ground_truth:
            print("="*70)
            print("GROUND TRUTH")
            print("="*70)
            if correct_source:
                print(f"Source: {extract_source_filename(correct_source)}")
            print(f"Answer: {ground_truth}\n")

        # Display top-5 chunks
        print("="*70)
        print("TOP-5 RETRIEVED CHUNKS")
        print("="*70)

        for i, chunk in enumerate(chunks, 1):
            # Highlight if this is from the correct source
            is_correct_source = False
            if correct_source:
                chunk_source = extract_source_filename(chunk['source'])
                correct_filename = extract_source_filename(correct_source)
                is_correct_source = (chunk_source == correct_filename)

            marker = "✓" if is_correct_source else " "
            print(f"\n[{marker}Chunk {i}]")
            print(f"  Source: {chunk['source']}")

            if use_reranker and 'rerank_score' in chunk:
                print(f"  Original score:  {chunk['original_score']:.4f}")
                print(f"  Reranker score:  {chunk['rerank_score']:.4f}")
                boost = chunk['rerank_score'] - chunk['original_score']
                print(f"  Score boost:     {boost:+.4f}")
            else:
                print(f"  Similarity score: {chunk['score']:.4f}")

            # Show more text preview
            preview = chunk['text'][:400].replace('\n', ' ').strip()
            # Clean up extra spaces
            preview = ' '.join(preview.split())
            print(f"  Text: {preview}...")

        print("\n" + "="*70)

        # Summary
        if correct_source:
            correct_chunks = sum(1 for c in chunks if extract_source_filename(c['source']) == extract_source_filename(correct_source))
            print(f"\n📊 Summary:")
            print(f"   Chunks from correct source: {correct_chunks}/5")

        sources = list(dict.fromkeys(c['source'] for c in chunks))
        print(f"   Unique sources: {len(sources)}")

        if use_reranker and 'rerank_score' in chunks[0]:
            avg_boost = sum(c['rerank_score'] - c['original_score'] for c in chunks) / len(chunks)
            print(f"   Avg score boost: {avg_boost:+.4f}")

        print()


def live_demo(use_reranker: bool = True):
    """Interactive retrieval demo - shows top-5 chunks with scores"""

    retriever = Retriever(use_reranker=use_reranker)

    print("="*70)
    print("  RAG RETRIEVAL DEMO (No LLM Generation)")
    print(f"  Reranker: {RERANKER_MODEL if use_reranker else 'DISABLED'}")
    print("="*70)
    print("  Type your question to see top-5 retrieved chunks.")
    print("  Type 'exit' to quit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break

        print()
        chunks = retriever.retrieve(question, top_k=5)

        if not chunks:
            print("❌ No relevant chunks found.\n")
            continue

        # Display top-5 chunks
        print("="*70)
        print("TOP-5 RETRIEVED CHUNKS")
        print("="*70)

        for i, chunk in enumerate(chunks, 1):
            print(f"\n[Chunk {i}]")
            print(f"  Source: {chunk['source']}")

            if use_reranker and 'rerank_score' in chunk:
                print(f"  Original score:  {chunk['original_score']:.4f}  (embedding similarity)")
                print(f"  Reranker score:  {chunk['rerank_score']:.4f}  ← RERANKED")
                boost = chunk['rerank_score'] - chunk['original_score']
                print(f"  Score boost:     {boost:+.4f}")
            else:
                print(f"  Similarity score: {chunk['score']:.4f}")

            # Show preview
            preview = chunk['text'][:250].replace('\n', ' ')
            print(f"  Preview: {preview}...")

        print("\n" + "="*70)

        # Summary stats
        sources = list(dict.fromkeys(c['source'] for c in chunks))
        print(f"\n📊 Summary:")
        print(f"   Total chunks: {len(chunks)}")
        print(f"   Unique sources: {len(sources)}")

        if use_reranker and 'rerank_score' in chunks[0]:
            avg_boost = sum(c['rerank_score'] - c['original_score'] for c in chunks) / len(chunks)
            reordered = sum(1 for i, c in enumerate(chunks) if c.get('original_score', 0) < chunks[0]['original_score'])
            print(f"   Avg score boost: {avg_boost:+.4f}")
            print(f"   Chunks reordered: {reordered}/5")

        print()


# ══════════════════════════════════════════════════════════════════════════════
# Retrieval Accuracy (Source Matching)
# ══════════════════════════════════════════════════════════════════════════════

def extract_source_filename(source_string: str) -> str:
    """Extract just the filename from source path"""
    return Path(source_string).name if source_string else "unknown"


def evaluate_retrieval_accuracy(qa_pairs_path: str = "qa_pairs.csv",
                                source_mapping_path: str = "qa_source_mapping.csv",
                                use_reranker: bool = True,
                                output_path: str = "retrieval_accuracy.csv"):
    """Evaluate retrieval accuracy (no LLM needed)"""

    if not os.path.exists(qa_pairs_path):
        print(f"❌  {qa_pairs_path} not found")
        return None

    qa = pd.read_csv(qa_pairs_path)[["id", "question", "answer"]].dropna()

    # Load source mapping
    source_map = {}
    if os.path.exists(source_mapping_path):
        mapping_df = pd.read_csv(source_mapping_path)
        source_map = dict(zip(mapping_df["id"], mapping_df["source"]))
        print(f"✓ Loaded source mapping for {len(source_map)} questions")
    else:
        print(f"⚠️  {source_mapping_path} not found - cannot evaluate accuracy")
        return None

    retriever = Retriever(use_reranker=use_reranker)
    results = []

    print(f"\n{'='*70}")
    print(f"RETRIEVAL ACCURACY EVALUATION")
    print(f"Reranker: {'ENABLED' if use_reranker else 'DISABLED'}")
    print(f"{'='*70}\n")

    for i, row in qa.iterrows():
        q_id = row["id"]
        question = row["question"]
        correct_source = source_map.get(q_id)

        print(f"[{i+1:02d}/60] Q{q_id}: {question[:60]}...")

        # Retrieve
        chunks = retriever.retrieve(question, top_k=5)

        if not chunks:
            print(f"  ⚠️  No chunks retrieved")
            results.append({
                "id": q_id,
                "question": question,
                "correct_source": correct_source,
                "top_1_source": None,
                "top_1_match": False,
                "top_5_match": False,
                "top_1_score": None,
            })
            continue

        # Check accuracy
        retrieved_sources = [extract_source_filename(c["source"]) for c in chunks]
        top_source = retrieved_sources[0]
        correct_filename = extract_source_filename(correct_source) if correct_source else None

        top_1_match = (correct_filename == top_source)
        top_5_match = (correct_filename in retrieved_sources)

        status = "✅" if top_1_match else ("🟡" if top_5_match else "❌")
        print(f"  {status} Top: {top_source[:30]} | Correct: {correct_filename[:30]}")

        results.append({
            "id": q_id,
            "question": question,
            "correct_source": correct_filename,
            "top_1_source": top_source,
            "top_1_match": top_1_match,
            "top_5_match": top_5_match,
            "top_1_score": chunks[0]["score"],
            "all_sources": "; ".join(retrieved_sources),
        })

    # Save
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)

    # Summary
    top1_acc = df["top_1_match"].mean() * 100
    top5_acc = df["top_5_match"].mean() * 100

    print(f"\n{'='*70}")
    print(f"RETRIEVAL ACCURACY SUMMARY")
    print(f"{'='*70}")
    print(f"  Total questions:   {len(df)}")
    print(f"  Top-1 accuracy:    {df['top_1_match'].sum()}/60 ({top1_acc:.1f}%)")
    print(f"  Top-5 accuracy:    {df['top_5_match'].sum()}/60 ({top5_acc:.1f}%)")
    print(f"\n  Results saved → {output_path}")
    print(f"{'='*70}\n")

    return df


# ══════════════════════════════════════════════════════════════════════════════
# Export Top-5 Chunks
# ══════════════════════════════════════════════════════════════════════════════

def export_top5_chunks(qa_pairs_path: str = "qa_pairs.csv",
                       use_reranker: bool = True,
                       output_path: str = "top5_chunks.json"):
    """Export top-5 chunks for all questions to JSON"""

    if not os.path.exists(qa_pairs_path):
        print(f"❌  {qa_pairs_path} not found")
        return

    qa = pd.read_csv(qa_pairs_path)[["id", "question", "answer"]].dropna()
    retriever = Retriever(use_reranker=use_reranker)

    print(f"\n{'='*70}")
    print(f"EXPORTING TOP-5 CHUNKS")
    print(f"Reranker: {'ENABLED' if use_reranker else 'DISABLED'}")
    print(f"{'='*70}\n")

    all_results = []

    for i, row in qa.iterrows():
        q_id = row["id"]
        question = row["question"]

        print(f"[{i+1:02d}/60] Q{q_id}: {question[:60]}...")

        chunks = retriever.retrieve(question, top_k=5)

        chunk_data = []
        for j, c in enumerate(chunks, 1):
            chunk_info = {
                "rank": j,
                "source": c["source"],
                "similarity_score": round(c.get("original_score", c["score"]), 4),
                "text": c["text"]
            }

            if use_reranker and "rerank_score" in c:
                chunk_info["reranker_score"] = round(c["rerank_score"], 4)
                chunk_info["score_boost"] = round(c["rerank_score"] - c["original_score"], 4)

            chunk_data.append(chunk_info)

        all_results.append({
            "question_id": q_id,
            "question": question,
            "ground_truth": row["answer"],
            "top_5_chunks": chunk_data
        })

    # Save
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"✓ Exported {len(all_results)} questions")
    print(f"  Output: {output_path}")
    print(f"{'='*70}\n")


# ══════════════════════════════════════════════════════════════════════════════
# Main Menu
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*70)
    print("  RAG RETRIEVAL SYSTEM (No LLM - Pure Retrieval)")
    print("="*70)
    print(f"\n  Reranker: {RERANKER_MODEL}")
    print("\n  Features:")
    print("  ✓ Vector search with Qdrant + Ollama embeddings")
    print("  ✓ Cross-encoder reranking")
    print("  ✓ Ground truth source verification")
    print("  ✓ Retrieval accuracy evaluation")
    print("  ✓ No LLM needed - no API costs!\n")

    while True:
        print("-"*70)
        print("Choose an option:")
        print()
        print("1. Live Demo (with ground truth verification) - with reranker")
        print("2. Live Demo (with ground truth verification) - without reranker")
        print()
        print("3. Free-form Demo (any question) - with reranker")
        print("4. Free-form Demo (any question) - without reranker")
        print()
        print("5. Evaluate Retrieval Accuracy - with reranker")
        print("6. Evaluate Retrieval Accuracy - without reranker")
        print()
        print("7. Compare reranker vs no-reranker (accuracy)")
        print()
        print("8. Export top-5 chunks to JSON - with reranker")
        print("9. Export top-5 chunks to JSON - without reranker")
        print()
        print("0. Exit")
        print()

        choice = input("Choice: ").strip()

        if choice == "0":
            print("Goodbye!")
            break

        elif choice == "1":
            live_demo_with_ground_truth(use_reranker=True)

        elif choice == "2":
            live_demo_with_ground_truth(use_reranker=False)

        elif choice == "3":
            live_demo(use_reranker=True)

        elif choice == "4":
            live_demo(use_reranker=False)

        elif choice == "5":
            evaluate_retrieval_accuracy(use_reranker=True,
                                       output_path="retrieval_WITH_reranker.csv")

        elif choice == "6":
            evaluate_retrieval_accuracy(use_reranker=False,
                                       output_path="retrieval_NO_reranker.csv")

        elif choice == "7":
            print("\nRunning both evaluations...\n")
            df_with = evaluate_retrieval_accuracy(use_reranker=True,
                                                 output_path="retrieval_WITH_reranker.csv")
            df_without = evaluate_retrieval_accuracy(use_reranker=False,
                                                    output_path="retrieval_NO_reranker.csv")

            if df_with is not None and df_without is not None:
                print("\n" + "="*70)
                print("COMPARISON: RERANKER vs NO RERANKER")
                print("="*70)
                print(f"  WITH reranker:")
                print(f"    Top-1 accuracy: {df_with['top_1_match'].mean()*100:.1f}%")
                print(f"    Top-5 accuracy: {df_with['top_5_match'].mean()*100:.1f}%")
                print(f"  WITHOUT reranker:")
                print(f"    Top-1 accuracy: {df_without['top_1_match'].mean()*100:.1f}%")
                print(f"    Top-5 accuracy: {df_without['top_5_match'].mean()*100:.1f}%")
                print(f"  Improvement:")
                print(f"    Top-1: {(df_with['top_1_match'].mean() - df_without['top_1_match'].mean())*100:+.1f}%")
                print(f"    Top-5: {(df_with['top_5_match'].mean() - df_without['top_5_match'].mean())*100:+.1f}%")
                print("="*70 + "\n")

        elif choice == "8":
            export_top5_chunks(use_reranker=True, output_path="top5_chunks_WITH_reranker.json")

        elif choice == "9":
            export_top5_chunks(use_reranker=False, output_path="top5_chunks_NO_reranker.json")

        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()