# An embedding converts text into a list of numbers called a vector.

# embed_documents(text)	Converts multiple documents into vectors
# embed_query(query)	Converts one user question into a vector

# embadding we required to generate for the pagecontent

# douments=[Document, Document, .......]

# text = [doc.page_content for doc in documents]

# vector = embeddings.embed_documents(text)

from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Your list of page_content
text = [
    "Python is a programming language",
    "FastAPI is a Python web framework",
    "MongoDB is a NoSQL database",
    "Django is a web framework",
    "Redis is an in-memory database"
]

# 1. Initialize the embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# 2. Generate embeddings for all page_content
vectors = embeddings.embed_documents(text)

# Display results
print("total length of text:", len(text))
print("total length of vectors:", len(vectors))

for i, vector in enumerate(vectors, start=1):
    print("embadding index:", i)
    print(f"dimentions: {vector[:5]}...")  # Display first 5 dimensions of the vector


# --------------------------------------------------------------------------------
