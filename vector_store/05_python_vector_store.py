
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


# 3. Extract page_content
text = [chunk.page_content for chunk in chunks]


# 4. Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# 5. Generate embeddings
vectors = embeddings.embed_documents(text)


# 6. Create Python vector store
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


# 7. Display vector store with index starting from 1
for index, record in enumerate(vector_store, start=1):

    print(f"\nRecord Index: {index}")

    print("\nText:")
    print(record["text"])

    print("\nMetadata:")
    print(record["meta_data"])

    print("\nEmbedding:")
    print(record["embedding"])

    print("=" * 80)


# 8. Total records
print(f"\nTotal Records Stored: {len(vector_store)}")
