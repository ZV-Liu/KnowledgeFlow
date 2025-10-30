from typing import List, Tuple

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from db import get_vector_store
from rag_config import PostgresConfig


def retrieve(
    *,
    category: str,
    query: str,
    k: int,
    embeddings,
    pg: PostgresConfig,
) -> List[Document]:
    vs = get_vector_store(pg, embeddings=embeddings, collection_name=category)
    retriever = vs.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)


def build_context(docs: List[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        meta = d.metadata or {}
        src = meta.get("source", "")
        parts.append(f"[{i}] ({src})\n{d.page_content}")
    return "\n\n".join(parts)


def answer_question(
    *,
    category: str,
    question: str,
    k: int,
    chat_model,
    embeddings,
    pg: PostgresConfig,
) -> Tuple[str, List[Document]]:
    docs = retrieve(category=category, query=question, k=k, embeddings=embeddings, pg=pg)
    context = build_context(docs)
    system = (
        "You are an expert tutor for the selected research direction."
        " Answer strictly based on the provided context snippets."
        " If the answer is not in context, say you don't know."
        f" Focus direction: {category}."
    )
    user_prompt = (
        "Context:\n" + context + "\n\n" +
        "Question: " + question + "\n" +
        "Instructions: cite snippets as [#] when relevant; reply in Chinese."
    )
    messages = [SystemMessage(system), HumanMessage(user_prompt)]
    resp = chat_model.invoke(messages)
    return resp.content, docs


