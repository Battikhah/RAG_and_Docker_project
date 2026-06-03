import os

from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from init_vector_store import init_qdrant

from dotenv import load_dotenv

queries = [
    "What was NVIDIA's first graphics accelerator called?",
    "Which company did NVIDIA acquire to enter the mobile processor market?",
    "What was Microsoft's first hardware product release?",
    "How much did Microsoft pay to acquire GitHub?",
    "In what year did Tesla begin production of the Roadster?",
    "Who succeeded Ze'ev Drori as CEO in October 2008?",
    "What was the name of the autonomous spaceport drone ship that achieved the first successful sea landing?",
    "What was the original name of Microsoft before it became Microsoft?"
]

# Retrevial Process:
# 1. Embed Query
# 2. Search in Vector Store via cosine similarity
# 3. Return relevant chunks (top k amount)

def embed_query(query, embedding_model):
    openai_embeddings = OpenAIEmbeddings(model=embedding_model)
    query_embedding = openai_embeddings.embed_query(query)
    return query_embedding

def search_vector_store(query_embedding, vector_store, top_k=5):
    results = vector_store.similarity_search_by_vector(query_embedding, k=top_k)
    return results

def main():
    load_dotenv()
    vector_store = init_qdrant()
    
    for query in queries:
        query_embedding = embed_query(query, embedding_model="text-embedding-3-small")
        relevant_docs = search_vector_store(query_embedding, vector_store, top_k=5)

        print(f"User Query: {query}")
        print("--- Context ---")
        for i, doc in enumerate(relevant_docs, 1):
            print(f"Document {i}:\n{doc.page_content}\n")

if __name__ == "__main__":
    main()