import os
from dotenv import load_dotenv

from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

load_dotenv()

def init_qdrant(EMBEDDING_MODEL="text-embedding-3-small", COLLECTION_NAME="company_docs", EMBEDDING_SIZE=1536):
    # Initialize the raw Qdrant client first, then wrap it with LangChain.
    api_key = os.getenv("QDRANT_API_KEY")
    url = os.getenv("QDRANT_URL")

    if not api_key or not url:
        raise ValueError("QDRANT_API_KEY and QDRANT_URL must be set in the environment variables.")
    
    qdrant_client = QdrantClient(
        url=url,
        api_key=api_key,
    )

    # Embedding function using OpenAI
    embedding_function = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    # Check if collection exists, if not create it
    if not qdrant_client.collection_exists(collection_name=COLLECTION_NAME):
        print (f"Collection '{COLLECTION_NAME}' does not exist. Creating collection...")
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_SIZE, distance=Distance.COSINE)
        )
        print(f"Collection '{COLLECTION_NAME}' created successfully.")
    else:
        print(f"Collection '{COLLECTION_NAME}' already exists. Skipping collection creation.")
    
    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=COLLECTION_NAME,
        embedding=embedding_function
    )


    return vector_store

if __name__ == "__main__":
    vector_store = init_qdrant()
    print("Qdrant vector store initialized successfully.")