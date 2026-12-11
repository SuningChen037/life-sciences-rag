"""
RAG query interface: retrieves relevant chunks from Chroma, then asks Claude.
Run after ingest.py has populated the vectorstore.
"""

import os
from dotenv import load_dotenv
load_dotenv()  # must be before langchain imports so tracing env vars are set

from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_cohere import CohereRerank
from langchain.retrievers import ContextualCompressionRetriever

CHROMA_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 20       # fetch more candidates for the reranker to score
RERANK_TOP_N = 5 # reranker keeps the best 5 to send to Claude

SYSTEM_PROMPT = (
    "You are an expert in medicine development. "
    "Answer the user's question using only the provided context. "
    "If the context does not contain enough information, say so clearly. "
    "Cite the source document and page number when possible."
)

RAG_TEMPLATE = """\
Context from medicine development documents:

{context}

Question: {question}
"""


def load_retriever() -> object:
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    reranker = CohereRerank(model="rerank-english-v3.0", top_n=RERANK_TOP_N)
    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=base_retriever,
    )


def format_docs(docs: list) -> str:
    parts = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[{source}, page {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def build_chain(retriever):
    llm = ChatAnthropic(
        model="claude-opus-4-7",
        max_tokens=4096,
        thinking={"type": "adaptive"},
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", RAG_TEMPLATE),
    ])

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def main():
    if not os.path.exists(CHROMA_DIR):
        print("Vectorstore not found. Run 'python ingest.py' first.")
        return

    print("Loading vectorstore…")
    retriever = load_retriever()
    chain = build_chain(retriever)
    print("Ready. Type 'quit' to exit.\n")

    while True:
        question = input("Question: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            break
        if not question:
            continue
        print("\nAnswer:")
        for chunk in chain.stream(question):
            print(chunk, end="", flush=True)
        print("\n")


if __name__ == "__main__":
    main()
