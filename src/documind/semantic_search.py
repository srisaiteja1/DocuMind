import numpy as np

from src.documind.embedding_model import generate_query_embedding

def semantic_search(
        query: str,
        embedded_chunks: list[dict],
        model,
        top_k: int=3
)-> list[dict]:
    """
    Find the most relavant document chunks
    using cosine similarity
    """
    if not query.strip():
        raise ValueError("Search query cannot be empty")
    if top_k<=0:
        raise ValueError("top_k must be greater than zero")
    if not embedded_chunks:
        return []
    #Convert the user's question into an embedding
    query_embedding=generate_query_embedding(query,model)

    # Convert query vector into NumPy Array
    query_vector= np.array(query_embedding)

    results=[]

    for chunk in embedded_chunks:

        chunk_vector=np.array(chunk["embedding"])


        similarity=np.dot(query_vector,chunk_vector)

        results.append({
            "chunk_id": chunk['chunk_id'],
            "page_number": chunk['page_number'],
            "text": chunk['text'],
            "similarity": float(similarity)
        }) 

    results.sort(
        key=lambda item: item['similarity'], reverse=True
    )

    return results[:top_k]

