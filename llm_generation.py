import os 
from dotenv import load_dotenv

from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import PromptTemplate
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_openai import ChatOpenAI

from init_vector_store import init_qdrant
from retrieval_pipeline import embed_query, search_vector_store

# Prompt Using LangChain's PromptTemplate
PROMPT_TEMPLATE =  PromptTemplate(
    input_variables=["context", "query"],
    template="You are a helpful assistant that answers questions based on the provided context. Use the following context to answer the question.\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"
)

def generate_response(query, vector_store):
    # Retrevial done by retrieval_pipeline.py
    query_embedding = embed_query(query, embedding_model="text-embedding-3-small")
    relevant_docs = search_vector_store(query_embedding, vector_store, top_k=2)

    # Generate Prompt
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    prompt = PROMPT_TEMPLATE.format(context=context, query=query)

    # Generate Response using OpenAI's GPT-3.5 Turbo
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.2)

    response = llm.invoke(prompt)

    return response

def main():
    load_dotenv()
    vector_store = init_qdrant()
    response = generate_response("What was NVIDIA's first graphics accelerator called?", vector_store)
    print(response)


if __name__ == "__main__":
    main()