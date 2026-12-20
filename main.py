
from src.documind.pdf_extractor import extract_pdf_text
from src.documind.text_chunker import chunk_pages
from src.documind.embedding_model import (
    load_embedding_model,
    generate_embeddings
)
from src.documind.semantic_search import semantic_search


def main():

    pdf_path = input("Enter PDF file path: ")

    try:
        # Step 1: Extract PDF text
        document = extract_pdf_text(pdf_path)

        print("\nPDF extraction completed.")
        print(f"File: {document['file_name']}")
        print(f"Total pages: {document['total_pages']}")

        # Step 2: Create chunks
        chunks = chunk_pages(document["pages"])

        print(f"\nTotal chunks created: {len(chunks)}")

        # Step 3: Load model
        print("\nLoading embedding model...")
        model = load_embedding_model()

        # Step 4: Generate embeddings
        print("\nGenerating embeddings...")
        embedded_chunks = generate_embeddings(chunks, model)

        print("\nEmbedding generation completed.")

        # Step 5: Search loop
        while True:

            query = input(
                "\nEnter your question (or type 'exit'): "
            )

            if query.lower().strip() == "exit":
                break

            results = semantic_search(
                query=query,
                embedded_chunks=embedded_chunks,
                model=model,
                top_k=3
            )

            print("\n--- Search Results ---")

            for result in results:

                print("\n------------------------")
                print(f"Chunk ID: {result['chunk_id']}")
                print(f"Page: {result['page_number']}")
                print(
                    f"Similarity: "
                    f"{result['similarity']:.4f}"
                )
                print(result["text"])

    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")

    except Exception:
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
