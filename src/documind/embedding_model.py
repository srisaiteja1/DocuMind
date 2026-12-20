
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model():
    """
    Load the embedding model.
    """
    model = SentenceTransformer(MODEL_NAME)
    return model


def generate_embeddings(chunks: list[dict], model) -> list[dict]:
    """
    Generate an embedding for every text chunk.
    """

    if not chunks:
        return []

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embedded_chunks = []

    for chunk, embedding in zip(chunks, embeddings):
        embedded_chunks.append({
            **chunk,
            "embedding": embedding.tolist()
        })

    return embedded_chunks


def generate_query_embedding(query: str, model) -> list[float]:
    """
    Generate an embedding for a user's search query.
    """

    embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    return embedding.tolist()
