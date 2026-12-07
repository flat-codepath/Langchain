from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document

# 1. Create documents
documents = [
    Document(
        page_content="Python is a programming language",
        metadata={"source": "python.txt", "page": 1}
    ),
    Document(
        page_content="FastAPI is a Python web framework",
        metadata={"source": "fastapi.txt", "page": 2}
    ),
    Document(
        page_content="MongoDB is a NoSQL database",
        metadata={"source": "mongodb.txt", "page": 3}
    )
]

# 2. Collect page_content from documents
text = [doc.page_content for doc in documents]

# 3. Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# 4. Generate embeddings
vectors = embeddings.embed_documents(text)

# 5. Display using zip()
for actual_pagecontent, metadata, vector in zip(
    text,
    [doc.metadata for doc in documents],
    vectors
):
    print("Actual Page Content:")
    print(actual_pagecontent)

    print("\nMetadata:")
    print(metadata)

    print("\nGenerated Embedding:")
    print(vector)

    print("=" * 80)