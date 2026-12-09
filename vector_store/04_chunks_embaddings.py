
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


# 2. Initialize RecursiveCharacterTextSplitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)


# 3. Split documents into chunks
chunks = text_splitter.split_documents(documents)


# 4. Collect page_content from chunks
text = [chunk.page_content for chunk in chunks]


# 5. Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# 6. Generate embeddings for chunks
vectors = embeddings.embed_documents(text)


# 7. Display chunk, metadata, and embedding using zip()
for actual_pagecontent, metadata, vector in zip(
    text,
    [chunk.metadata for chunk in chunks],
    vectors
):

    print("Actual Page Content:")
    print(actual_pagecontent)

    print("\nMetadata:")
    print(metadata)

    print("\nGenerated Embedding:")
    print(vector)

    print("=" * 80)
