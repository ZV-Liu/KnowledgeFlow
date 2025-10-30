import os
from typing import Iterable, List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from db import get_vector_store
from rag_config import PostgresConfig
from doc_loader import load_documents


def split_documents(
    docs: List[Document],
    *,
    chunk_size: int,
    chunk_overlap: int,
    add_start_index: bool = True,
    separators: Optional[List[str]] = None,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=add_start_index,
        separators=separators or ["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)


def ingest_file(
    file_path: str,
    *,
    category: str,
    embeddings,
    chat_model,
    pg: PostgresConfig,
    chunk_size: int,
    chunk_overlap: int,
    add_start_index: bool = True,
    separators: Optional[List[str]] = None,
) -> int:
    """Load a file, split to chunks, and add to PGVector collection for the category.
    Returns number of chunks stored.
    """
    raw_docs = load_documents(file_path, chat_model)
    for d in raw_docs:
        d.metadata = {**(d.metadata or {}), "source": os.path.basename(file_path), "category": category}
    chunks = split_documents(
        raw_docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=add_start_index,
        separators=separators,
    )
    vs = get_vector_store(pg, embeddings=embeddings, collection_name=category)
    vs.add_documents(chunks)
    return len(chunks)


