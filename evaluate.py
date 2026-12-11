"""
RAGAS evaluation: compares RAG pipeline with and without CohereRerank.
Run after ingest.py has populated the vectorstore.
"""

import os
import json
import sys
from dotenv import load_dotenv
load_dotenv()

from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_cohere import CohereRerank
from langchain.retrievers import ContextualCompressionRetriever
from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.metrics import faithfulness, answer_relevancy, LLMContextPrecisionWithoutReference
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

CHROMA_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 20
RERANK_TOP_N = 5

TEST_QUESTIONS = [
    "What are the main classes of medications used to treat type 2 diabetes?",
    "How does insulin therapy work for diabetes management?",
    "What are the side effects of metformin?",
    "What lifestyle changes are recommended alongside diabetes medication?",
    "How is blood glucose monitoring used in diabetes treatment?",
]


def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings), embeddings


def load_retriever_without_rerank(vectorstore):
    return vectorstore.as_retriever(search_kwargs={"k": RERANK_TOP_N})


def load_retriever_with_rerank(vectorstore):
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    reranker = CohereRerank(model="rerank-english-v3.0", top_n=RERANK_TOP_N)
    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=base_retriever,
    )


def build_samples(retriever, llm, label) -> list[SingleTurnSample]:
    samples = []
    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"  [{label}] [{i}/{len(TEST_QUESTIONS)}] {question}")
        docs = retriever.invoke(question)
        contexts = [doc.page_content for doc in docs]
        context_text = "\n\n---\n\n".join(
            f"[{doc.metadata.get('source', 'unknown')}, page {doc.metadata.get('page', '?')}]\n{doc.page_content}"
            for doc in docs
        )
        messages = [
            ("system",
             "You are an expert in medicine development. "
             "Answer the user's question using only the provided context. "
             "If the context does not contain enough information, say so clearly."),
            ("human", f"Context:\n{context_text}\n\nQuestion: {question}"),
        ]
        response = llm.invoke(messages)
        content = response.content
        if isinstance(content, list):
            answer = " ".join(b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text")
        else:
            answer = content
        samples.append(SingleTurnSample(
            user_input=question,
            retrieved_contexts=contexts,
            response=answer,
        ))
    return samples


def save_samples(samples: list[SingleTurnSample], path: str):
    data = [
        {"user_input": s.user_input, "retrieved_contexts": s.retrieved_contexts, "response": s.response}
        for s in samples
    ]
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Saved to {path}")


def load_samples(path: str) -> list[SingleTurnSample]:
    with open(path) as f:
        data = json.load(f)
    return [SingleTurnSample(**d) for d in data]


def run_ragas(samples, ragas_llm, ragas_embeddings) -> dict:
    dataset = EvaluationDataset(samples=samples)
    context_precision = LLMContextPrecisionWithoutReference()
    results = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
    )
    df = results.to_pandas()
    return {
        "faithfulness": results["faithfulness"],
        "answer_relevancy": results["answer_relevancy"],
        "llm_context_precision_without_reference": results["llm_context_precision_without_reference"],
        "per_question": df[
            ["user_input", "faithfulness", "answer_relevancy", "llm_context_precision_without_reference"]
        ].to_dict("records"),
    }


def avg(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def print_comparison(scores_no_rerank, scores_rerank):
    metrics = [
        ("faithfulness", "Faithfulness      "),
        ("answer_relevancy", "Answer Relevancy  "),
        ("llm_context_precision_without_reference", "Context Precision "),
    ]

    print("\n=== RAGAS Comparison: Without Rerank vs With Rerank ===")
    print(f"{'Metric':<22}  {'No Rerank':>10}  {'Rerank':>10}  {'Change':>10}")
    print("-" * 58)
    for key, label in metrics:
        no_r = avg(scores_no_rerank[key])
        with_r = avg(scores_rerank[key])
        delta = with_r - no_r
        sign = "+" if delta >= 0 else ""
        print(f"{label}  {no_r:>10.3f}  {with_r:>10.3f}  {sign}{delta:>9.3f}")

    print("\nScore guide: 0.0 = worst, 1.0 = best")

    print("\n--- Per-question breakdown ---")
    for no_r_row, r_row in zip(scores_no_rerank["per_question"], scores_rerank["per_question"]):
        print(f"\n  Q: {no_r_row['user_input'][:80]}")
        print(f"  {'Metric':<22}  {'No Rerank':>10}  {'With Rerank':>11}")
        for key, label in metrics:
            no_val = no_r_row.get(key) or 0
            r_val = r_row.get(key) or 0
            print(f"  {label}  {no_val:>10.3f}  {r_val:>11.3f}")


def main():
    fresh = "--fresh" in sys.argv
    cache_no_rerank = "ragas_samples_no_rerank.json"
    cache_rerank = "ragas_samples_rerank.json"

    if not fresh and os.path.exists(cache_no_rerank) and os.path.exists(cache_rerank):
        print("Loading cached samples (use --fresh to regenerate)…")
        samples_no_rerank = load_samples(cache_no_rerank)
        samples_rerank = load_samples(cache_rerank)
    else:
        if not os.path.exists(CHROMA_DIR):
            print("Vectorstore not found. Run 'python ingest.py' first.")
            return
        print("Loading vectorstore…")
        vectorstore, _ = load_vectorstore()
        retriever_no_rerank = load_retriever_without_rerank(vectorstore)
        retriever_rerank = load_retriever_with_rerank(vectorstore)
        llm = ChatAnthropic(
            model="claude-opus-4-7",
            max_tokens=2048,
            thinking={"type": "adaptive"},
        )
        print("Generating answers without rerank…")
        samples_no_rerank = build_samples(retriever_no_rerank, llm, "no rerank")
        save_samples(samples_no_rerank, cache_no_rerank)

        print("Generating answers with rerank…")
        samples_rerank = build_samples(retriever_rerank, llm, "rerank")
        save_samples(samples_rerank, cache_rerank)

    ragas_llm = LangchainLLMWrapper(ChatAnthropic(
        model="claude-haiku-4-5",
        max_tokens=2048,
    ))
    ragas_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    )

    print("\nRunning RAGAS on no-rerank pipeline…")
    scores_no_rerank = run_ragas(samples_no_rerank, ragas_llm, ragas_embeddings)

    print("Running RAGAS on rerank pipeline…")
    scores_rerank = run_ragas(samples_rerank, ragas_llm, ragas_embeddings)

    with open("ragas_results.json", "w") as f:
        json.dump({"no_rerank": scores_no_rerank, "rerank": scores_rerank}, f, indent=2)
    print("Results saved to ragas_results.json")

    print_comparison(scores_no_rerank, scores_rerank)


def display():
    if not os.path.exists("ragas_results.json"):
        print("No saved results found. Run evaluate.py first.")
        return
    with open("ragas_results.json") as f:
        data = json.load(f)
    print_comparison(data["no_rerank"], data["rerank"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--display":
        display()
    else:
        main()
