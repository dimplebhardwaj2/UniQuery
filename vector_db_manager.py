from uuid import uuid4

from chromadb.config import Settings
from langchain_community.vectorstores import Chroma

from data_handler import split_documents


def create_vector_db(documents, embeddings):
    """Build an in-memory collection for one set of documents."""
    chunks = split_documents(documents)
    if not chunks:
        raise ValueError("There is no readable text to index.")

    database = Chroma(
        collection_name=f"uniquery-{uuid4().hex}",
        embedding_function=embeddings,
        client_settings=Settings(anonymized_telemetry=False),
    )
    try:
        database.add_documents(chunks)
    except Exception:
        database.delete_collection()
        raise
    return database
