
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings


# 1. Create documents
documents = [
    Document(
        page_content="""
        Python is a popular programming language.
        It is used for web development, data science,
        artificial intelligence and automation.

        FastAPI is a modern Python web framework.
        It is used to build APIs quickly.
        FastAPI supports asynchronous programming
        and request validation using Pydantic.

        MongoDB is a NoSQL database.
        It stores data in flexible document structures.
        MongoDB is commonly used in backend applications.
        """,
        metadata={"source": "backend_guide.txt", "page": 1}
    )
]


# 2. Split the documents into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=30
)

chunks = text_splitter.split_documents(documents)


# 3. Collect page_content from every chunk
text = [chunk.page_content for chunk in chunks]


# 4. Initialize the embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# 5. Generate embeddings for all chunks
vectors = embeddings.embed_documents(text)


# 6. Print chunk content, metadata and embedding using zip()
for actual_pagecontent, metadata, vector in zip(
    text,
    [chunk.metadata for chunk in chunks],
    vectors,
):

    print("\nActual Chunk Content:")
    print(actual_pagecontent)

    print("\nMetadata:")
    print(metadata)

    print("\nGenerated Embedding:")
    print(vector[:7]) # Display first 7 dimensions of the vector

    print("=" * 80)


for index, (vector, chunk) in enumerate(zip(vectors, chunks), start=1):
    print(f"Chunk {index}")
    print(f"  Content: {chunk.page_content}")
    print(f"  Embedding (first 7 dimensions): {vector[:7]}")
    print(f"  Metadata: {chunk.metadata}")
    print("=" * 80)
