from typing import Optional

from langchain_postgres import PGVector

from rag_config import PostgresConfig


def get_vector_store(
    pg: PostgresConfig,
    embeddings,
    collection_name: str,
    pre_delete_collection: bool = False,
) -> PGVector:
    if not pg.connection:
        raise ValueError(
            "Postgres connection string not set. Configure POSTGRES_CONN or config.yaml"
        )
    return PGVector(
        embeddings=embeddings,
        collection_name=collection_name,
        connection=pg.connection,
        use_jsonb=pg.use_jsonb,
        pre_delete_collection=pre_delete_collection,
    )


