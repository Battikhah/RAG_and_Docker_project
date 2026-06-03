import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from init_vector_store import init_qdrant

from dotenv import load_dotenv

load_dotenv()

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "company_docs")
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_SIZE = 1536

def load_files(directory):
    # Load all text files
    if not os.path.exists(directory):
        raise FileNotFoundError(f"Directory {directory} does not exist.")
    
    loader = DirectoryLoader(directory, glob="**/*.txt", loader_cls=TextLoader)

    documents = loader.load()

    if not documents:
        raise ValueError(f"No text files found in directory {directory}.")
    
    return documents

def chunk_files(documents):
    # Chunk the files into smaller pieces
    text_splitter = CharacterTextSplitter(chunk_size=1010, chunk_overlap=200)

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No chunks were created from the documents.")
    
    return chunks

def create_embeddings(documents, vector_store):
    # Embed and store the chunks in Qdrant through LangChain.
    vector_store.add_documents(documents)

def main():
    loaded_files = load_files("docs")
    chunks = chunk_files(loaded_files)
    vector_store = init_qdrant(EMBEDDING_MODEL=EMBEDDING_MODEL, COLLECTION_NAME=COLLECTION_NAME, EMBEDDING_SIZE=EMBEDDING_SIZE)
    create_embeddings(chunks, vector_store)

    pass

if __name__ == "__main__":
    main()
