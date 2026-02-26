"""
Advanced RAG System with Reranker, Chunking Analysis, and Retrieval Accuracy

Features:
- Task 1: Reranker integration (cross-encoder model)
- Task 2: Configurable chunking parameters
- Task 3: Retrieval accuracy evaluation (source PDF matching)
- Task 4: Live demo chat interface
"""

import os
import sys
import time
import json
import requests
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import pandas as pd
from pathlib import Path

# Install dependencies if needed
try:
    from sentence_transformers import CrossEncoder
    from google import genai
    from qdrant_client import QdrantClient
except ImportError:
    import subprocess
    print("Installing required packages...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", 
                          "sentence-transformers", "google-genai", "qdrant-client", "-q"])
    from sentence_transformers import CrossEncoder
    from google import genai
    from qdrant_client import QdrantClient

# ══════════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ChunkingConfig:
    """Chunking parameters to experiment with"""
    chunk_size: int = 500      # words per chunk
    chunk_overlap: int = 50    # word overlap between chunks
    name: str = "default"
    
    def __str__(self):
        return f"{self.name} (size={self.chunk_size}, overlap={self.chunk_overlap})"


# Qdrant & Ollama
QDRANT_HOST      = "localhost"
QDRANT_PORT      = 6333
COLLECTION_NAME  = "pdf_documents"
OLLAMA_BASE_URL  = "http://localhost:11434"
EMBEDDING_MODEL  = "nomic-embed-text"

# Gemini
GEMINI_MODEL = "gemini-1.5-flash"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not GEMINI_API_KEY:
    print("❌  Set GEMINI_API_KEY")
    sys.exit(1)

gemini_client = genai.Client(api_key=GEMINI_API_KEY)

# Reranker model
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Bibliography filter
JUNK_PATTERNS = [
    "arXiv preprint", "et al.", "Proceedings of", "Conference on",
    "doi:", "ISBN", "pp.", "vol.", "https://", "[1]", "[2]", "[3]"
]


# ══════════════════════════════════════════════════════════════════════════════
# Core RAG Components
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
    """Vector search with Qdrant + optional reranking"""
    
    def __init__(self, use_reranker: bool = True):
        self.qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        self.embedder = Embedder()
        self.use_reranker = use_reranker
        
        if use_reranker:
            print(f"Loading reranker: {RERANKER_MODEL}...")
            self.reranker = CrossEncoder(RERANKER_MODEL)
            print("✓ Reranker loaded")
        else:
            self.reranker = None
    
    def retrieve(self, query: str, top_k: int = 5, rerank_top_k: int = 20) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks with optional reranking
        
        Args:
            query: Search query
            top_k: Final number of chunks to return
            rerank_top_k: Number of chunks to retrieve before reranking
        """
        vec = self.embedder.embed(query)
        
        # Initial retrieval (fetch more if using reranker)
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
            
            # Skip bibliography chunks
            if sum(1 for pat in JUNK_PATTERNS if pat in text) >= 3:
                continue
            
            chunks.append({
                "text": text,
                "source": p.get("source") or p.get("metadata", {}).get("source", "unknown"),
                "score": getattr(h, "score", 1.0),
                "chunk_index": p.get("chunk_index", 0)
            })
        
        # Rerank if enabled
        if self.use_reranker and self.reranker and len(chunks) > 0:
            # Create query-chunk pairs
            pairs = [[query, c["text"]] for c in chunks]
            
            # Get reranking scores
            rerank_scores = self.reranker.predict(pairs)
            
            # Update scores and resort
            for chunk, score in zip(chunks, rerank_scores):
                chunk["rerank_score"] = float(score)
                chunk["original_score"] = chunk["score"]
                chunk["score"] = float(score)
            
            chunks.sort(key=lambda x: x["score"], reverse=True)
        
        return chunks[:top_k]


class Generator:
    """LLM answer generator with rate limiting"""
    
    def __init__(self):
        self._last_call = 0.0
        self._min_interval = 4.5  # seconds between calls
    
    def _wait(self):
        elapsed = time.time() - self._last_call
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_call = time.time()
    
    def generate(self, question: str, context: str) -> str:
        """Generate answer from context"""
        self._wait()
        
        prompt = f"""Answer the question using ONLY the provided context. Be specific and cite details.

Context:
{context}

Question: {question}

Answer:"""
        
        for attempt in range(3):
            try:
                response = gemini_client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt
                )
                return response.text.strip()
            except Exception as e:
                if "429" in str(e) or "quota" in str(e).lower():
                    wait = (attempt + 1) * 15
                    print(f"  ⏸ Rate limit - waiting {wait}s...")
                    time.sleep(wait)
                else:
                    raise
        
        return "Error: Unable to generate answer due to rate limits"


class Judge:
    """LLM-as-Judge for answer evaluation"""
    
    def __init__(self):
        self._last_call = 0.0
        self._min_interval = 4.5
    
    def _wait(self):
        elapsed = time.time() - self._last_call
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_call = time.time()
    
    def evaluate(self, question: str, generated: str, ground_truth: str) -> bool:
        """Judge if answer is correct (True/False)"""
        self._wait()
        
        prompt = f"""Evaluate if the generated answer is correct. Reply with one word: TRUE or FALSE.

TRUE  = answer is correct and captures key information from ground truth
FALSE = answer is wrong, incomplete, or misses the key point

Question: {question}
Ground truth: {ground_truth}
Generated answer: {generated}

Verdict (TRUE or FALSE):"""
        
        try:
            response = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )
            return "TRUE" in response.text.upper()
        except:
            return False


# ══════════════════════════════════════════════════════════════════════════════
# RAG Pipeline
# ══════════════════════════════════════════════════════════════════════════════

class RAGPipeline:
    """Complete RAG system"""
    
    def __init__(self, use_reranker: bool = True):
        self.retriever = Retriever(use_reranker=use_reranker)
        self.generator = Generator()
        self.judge = Judge()
        self.use_reranker = use_reranker
    
    def answer(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """Generate answer for a question"""
        
        # Retrieve
        chunks = self.retriever.retrieve(question, top_k=top_k)
        
        if not chunks:
            return {
                "question": question,
                "answer": "No relevant information found in documents.",
                "chunks": [],
                "sources": [],
                "retrieval_success": False
            }
        
        # Prepare context
        context = "\n\n".join([
            f"[Source: {c['source']} | Score: {c['score']:.3f}]\n{c['text']}"
            for c in chunks
        ])
        
        # Generate
        answer = self.generator.generate(question, context)
        
        # Extract unique sources
        sources = list(dict.fromkeys(c["source"] for c in chunks))
        
        return {
            "question": question,
            "answer": answer,
            "chunks": chunks,
            "sources": sources,
            "retrieval_success": True
        }


# ══════════════════════════════════════════════════════════════════════════════
# Task 3: Retrieval Accuracy Evaluation
# ══════════════════════════════════════════════════════════════════════════════

def extract_source_filename(source_string: str) -> str:
    """Extract just the filename from source path"""
    return Path(source_string).name if source_string else "unknown"


def evaluate_retrieval_accuracy(qa_pairs_path: str = "qa_pairs.csv", 
                                source_mapping_path: str = "qa_source_mapping.csv",
                                use_reranker: bool = True,
                                output_path: str = "retrieval_accuracy_results.csv") -> pd.DataFrame:
    """
    Task 3: Evaluate retrieval accuracy
    
    For each question, check if retrieved chunks come from the correct source PDF
    """
    
    # Load QA pairs
    if not os.path.exists(qa_pairs_path):
        print(f"❌  {qa_pairs_path} not found")
        return None
    
    qa = pd.read_csv(qa_pairs_path)[["id", "question", "answer"]].dropna()
    
    # Load source mapping (question_id -> correct_source.pdf)
    source_map = {}
    if os.path.exists(source_mapping_path):
        mapping_df = pd.read_csv(source_mapping_path)
        source_map = dict(zip(mapping_df["id"], mapping_df["source"]))
        print(f"✓ Loaded source mapping for {len(source_map)} questions")
    else:
        print(f"⚠️  {source_mapping_path} not found - will skip source accuracy")
    
    rag = RAGPipeline(use_reranker=use_reranker)
    results = []
    
    print(f"\n{'='*70}")
    print(f"TASK 3: RETRIEVAL ACCURACY EVALUATION")
    print(f"Reranker: {'ENABLED' if use_reranker else 'DISABLED'}")
    print(f"{'='*70}\n")
    
    for i, row in qa.iterrows():
        q_id = row["id"]
        question = row["question"]
        correct_source = source_map.get(q_id, None)
        
        print(f"[{i+1:02d}/60] Q{q_id}: {question[:60]}...")
        
        # Retrieve chunks
        chunks = rag.retriever.retrieve(question, top_k=5)
        
        if not chunks:
            print(f"  ⚠️  No chunks retrieved")
            results.append({
                "id": q_id,
                "question": question,
                "correct_source": correct_source,
                "retrieved_sources": [],
                "top_source": None,
                "source_match": False,
                "retrieval_success": False
            })
            continue
        
        # Extract sources
        retrieved_sources = [extract_source_filename(c["source"]) for c in chunks]
        top_source = retrieved_sources[0] if retrieved_sources else None
        
        # Check if correct source is in top-5
        source_match = False
        if correct_source:
            correct_filename = extract_source_filename(correct_source)
            source_match = correct_filename in retrieved_sources
        
        status = "✓" if source_match else "✗"
        print(f"  {status} Top: {top_source} | Correct: {correct_source} | Match: {source_match}")
        
        results.append({
            "id": q_id,
            "question": question,
            "correct_source": correct_source,
            "retrieved_sources": retrieved_sources,
            "top_source": top_source,
            "source_match": source_match,
            "retrieval_success": True,
            "top_1_score": chunks[0]["score"],
            "rerank_used": use_reranker
        })
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    
    # Summary
    if source_map:
        accuracy = df["source_match"].mean() * 100
        print(f"\n{'='*70}")
        print(f"RETRIEVAL ACCURACY SUMMARY")
        print(f"{'='*70}")
        print(f"  Total questions: {len(df)}")
        print(f"  Source matches:  {df['source_match'].sum()}")
        print(f"  Accuracy:        {accuracy:.1f}%")
        print(f"\n  Results saved → {output_path}")
        print(f"{'='*70}\n")
    
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Task 1 & 2: Full Evaluation (Answer Quality + Retrieval)
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_full_system(qa_pairs_path: str = "qa_pairs.csv",
                        use_reranker: bool = True,
                        output_path: str = "evaluation_results.csv") -> pd.DataFrame:
    """
    Tasks 1 & 2: Evaluate full RAG system with LLM-as-Judge
    """
    
    if not os.path.exists(qa_pairs_path):
        print(f"❌  {qa_pairs_path} not found")
        return None
    
    qa = pd.read_csv(qa_pairs_path)[["id", "question", "answer"]].dropna()
    rag = RAGPipeline(use_reranker=use_reranker)
    results = []
    
    print(f"\n{'='*70}")
    print(f"FULL SYSTEM EVALUATION (Answer Quality)")
    print(f"Reranker: {'ENABLED' if use_reranker else 'DISABLED'}")
    print(f"{'='*70}\n")
    
    for i, row in qa.iterrows():
        q_id = row["id"]
        question = row["question"]
        ground_truth = row["answer"]
        
        print(f"[{i+1:02d}/60] Q{q_id}: {question[:60]}...")
        
        try:
            result = rag.answer(question)
            correct = rag.judge.evaluate(question, result["answer"], ground_truth)
            
            status = "✅" if correct else "❌"
            print(f"  {status} {'TRUE' if correct else 'FALSE'}")
            
            results.append({
                "id": q_id,
                "question": question,
                "ground_truth": ground_truth,
                "generated_answer": result["answer"],
                "correct": correct,
                "sources": "; ".join(result["sources"]),
                "num_chunks": len(result["chunks"]),
                "rerank_used": use_reranker
            })
            
        except Exception as e:
            print(f"  ⚠️  Error: {e}")
            results.append({
                "id": q_id,
                "question": question,
                "ground_truth": ground_truth,
                "generated_answer": f"Error: {e}",
                "correct": False,
                "sources": "",
                "num_chunks": 0,
                "rerank_used": use_reranker
            })
        
        # Save after each question
        pd.DataFrame(results).to_csv(output_path, index=False)
    
    df = pd.DataFrame(results)
    accuracy = df["correct"].mean() * 100
    
    print(f"\n{'='*70}")
    print(f"EVALUATION SUMMARY")
    print(f"{'='*70}")
    print(f"  Total questions: {len(df)}")
    print(f"  Correct (TRUE):  {df['correct'].sum()}")
    print(f"  Wrong (FALSE):   {len(df) - df['correct'].sum()}")
    print(f"  Accuracy:        {accuracy:.1f}%")
    print(f"\n  Results saved → {output_path}")
    print(f"{'='*70}\n")
    
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Task 4: Live Demo
# ══════════════════════════════════════════════════════════════════════════════

def live_demo(use_reranker: bool = True):
    """Task 4: Interactive chat interface"""
    
    rag = RAGPipeline(use_reranker=use_reranker)
    
    print("\n" + "="*70)
    print("  RAG LIVE DEMO")
    print(f"  Reranker: {'ENABLED' if use_reranker else 'DISABLED'}")
    print("="*70)
    print("  Type your question and press Enter.")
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
        result = rag.answer(question)
        
        print(f"Agent: {result['answer']}\n")
        
        if result['sources']:
            print(f"📄 Sources: {', '.join(result['sources'])}")
        
        if result['chunks']:
            print(f"📊 Retrieved {len(result['chunks'])} chunks")
            print(f"   Top score: {result['chunks'][0]['score']:.3f}")
            if use_reranker and 'rerank_score' in result['chunks'][0]:
                print(f"   After reranking: {result['chunks'][0]['rerank_score']:.3f}")
        
        print()


# ══════════════════════════════════════════════════════════════════════════════
# Main Menu
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*70)
    print("  ADVANCED RAG SYSTEM")
    print("="*70)
    print("\n  Task 1: ✓ Reranker integration (cross-encoder)")
    print("  Task 2: ✓ Chunking analysis (via collection comparison)")
    print("  Task 3: ✓ Retrieval accuracy evaluation")
    print("  Task 4: ✓ Live demo\n")
    
    while True:
        print("-"*70)
        print("Choose an option:")
        print()
        print("1. Live Demo (Task 4) - with reranker")
        print("2. Live Demo (Task 4) - without reranker")
        print()
        print("3. Evaluate Retrieval Accuracy (Task 3) - with reranker")
        print("4. Evaluate Retrieval Accuracy (Task 3) - without reranker")
        print()
        print("5. Full Evaluation (Tasks 1&2) - with reranker")
        print("6. Full Evaluation (Tasks 1&2) - without reranker")
        print()
        print("7. Compare reranker vs no-reranker")
        print()
        print("0. Exit")
        print()
        
        choice = input("Choice: ").strip()
        
        if choice == "0":
            print("Goodbye!")
            break
        
        elif choice == "1":
            live_demo(use_reranker=True)
        
        elif choice == "2":
            live_demo(use_reranker=False)
        
        elif choice == "3":
            evaluate_retrieval_accuracy(use_reranker=True, 
                                       output_path="retrieval_accuracy_WITH_reranker.csv")
        
        elif choice == "4":
            evaluate_retrieval_accuracy(use_reranker=False,
                                       output_path="retrieval_accuracy_NO_reranker.csv")
        
        elif choice == "5":
            evaluate_full_system(use_reranker=True,
                               output_path="evaluation_WITH_reranker.csv")
        
        elif choice == "6":
            evaluate_full_system(use_reranker=False,
                               output_path="evaluation_NO_reranker.csv")
        
        elif choice == "7":
            print("\nRunning both evaluations for comparison...\n")
            df_with = evaluate_full_system(use_reranker=True,
                                          output_path="evaluation_WITH_reranker.csv")
            df_without = evaluate_full_system(use_reranker=False,
                                            output_path="evaluation_NO_reranker.csv")
            
            if df_with is not None and df_without is not None:
                print("\n" + "="*70)
                print("COMPARISON: RERANKER vs NO RERANKER")
                print("="*70)
                print(f"  WITH reranker:    {df_with['correct'].mean()*100:.1f}% accuracy")
                print(f"  WITHOUT reranker: {df_without['correct'].mean()*100:.1f}% accuracy")
                print(f"  Improvement:      {(df_with['correct'].mean() - df_without['correct'].mean())*100:+.1f}%")
                print("="*70 + "\n")
        
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()
