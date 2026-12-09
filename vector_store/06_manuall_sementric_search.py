
import math

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings


# 1. Create documents
documents = [
    Document(
        page_content="""Python is a programming language.
        Python is widely used for backend development.
        FastAPI is a modern Python web framework.
        Django is another popular Python framework.
        Python supports object-oriented programming.
        Python is also used in artificial intelligence.""",
        metadata={"source": "python.txt", "page": 1}
    ),

    Document(
        page_content="""MongoDB is a NoSQL database.
        It stores data in BSON documents.
        MongoDB supports flexible document structures.
        It is commonly used with Python applications.""",
        metadata={"source": "mongodb.txt", "page": 2}
    )
]


# 2. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = text_splitter.split_documents(documents)


# 3. Collect page_content
text = [chunk.page_content for chunk in chunks]


# 4. Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# 5. Generate document embeddings
vectors = embeddings.embed_documents(text)


# 6. Create vector_store
vector_store = []

for actual_pagecontent, metadata, vector in zip(
    text,
    [chunk.metadata for chunk in chunks],
    vectors
):
    record = {
        "text": actual_pagecontent,
        "meta_data": metadata,
        "embedding": vector
    }

    vector_store.append(record)


# 7. Manual Cosine Similarity function
def cosine_similarity(vector1, vector2):

    # Calculate dot product
    dot_product = sum(
        a * b for a, b in zip(vector1, vector2)
    )

    # Calculate magnitude of vector1
    magnitude1 = math.sqrt(
        sum(a * a for a in vector1)
    )

    # Calculate magnitude of vector2
    magnitude2 = math.sqrt(
        sum(b * b for b in vector2)
    )

    # Avoid division by zero
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0

    # Calculate cosine similarity
    similarity = dot_product / (magnitude1 * magnitude2)

    return similarity


# 8. Manual Semantic Search function
def semantic_search(query, vector_store, top_k=3):

    # Generate embedding for user query
    query_embedding = embeddings.embed_query(query)

    results = []

    # Compare query embedding with every stored embedding
    for record in vector_store:

        document_embedding = record["embedding"]

        score = cosine_similarity(
            query_embedding,
            document_embedding
        )

        # Store matching chunk and similarity score
        results.append({
            "text": record["text"],
            "meta_data": record["meta_data"],
            "score": score
        })

    # Sort by similarity score, highest first
    results.sort(
        key=lambda record: record["score"],
        reverse=True
    )

    # Return top K matched chunks
    return results[:top_k]


# 9. Search using a user query
query = "What is Python used for?"

top_results = semantic_search(
    query=query,
    vector_store=vector_store,
    top_k=3
)


# 10. Print top 3 matched chunks
for index, result in enumerate(top_results, start=1):

    print(f"\nTop Match: {index}")

    print("\nSimilarity Score:")
    print(result["score"])

    print("\nMatched Chunk:")
    print(result["text"])

    print("\nMetadata:")
    print(result["meta_data"])

    print("=" * 80)
