from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
import os
import shutil
import chromadb
import streamlit as st
from chromadb.config import Settings

VECTOR_DB_PATH = "./data/chroma_db"

def get_embeddings(provider="openai", model_name=None):
    """
    Returns the embedding model based on provider.
    
    Args:
        provider: "openai" or "huggingface"
        model_name: Optional model name override
    """
    if provider == "huggingface":
        # Use a popular, efficient local model
        if model_name is None:
            model_name = "all-MiniLM-L6-v2"  # Fast, 384 dimensions, good quality
        
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={
                'device': 'cpu'
            },
            encode_kwargs={'normalize_embeddings': True}
        )
    else:  # openai
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OpenAI API Key is missing. Please provide it in the sidebar.")
        
        if model_name is None:
            model_name = "text-embedding-3-small"
        
        return OpenAIEmbeddings(model=model_name)

@st.cache_resource
def get_chroma_client():
    """
    Returns a ChromaDB client with proper settings.
    """
    # Ensure directory exists
    os.makedirs(VECTOR_DB_PATH, exist_ok=True)
    
    # Create client with persistent settings
    client = chromadb.PersistentClient(
        path=VECTOR_DB_PATH,
        settings=Settings(
            anonymized_telemetry=False,
            allow_reset=True
        )
    )
    return client

def create_vector_store(documents, provider="openai", embedding_model_name=None):
    """
    Creates a Chroma vector store from documents.
    
    Args:
        documents: List of documents to embed
        provider: "openai" or "huggingface"
        embedding_model_name: Optional model name
    """
    embeddings = get_embeddings(provider, embedding_model_name)
    client = get_chroma_client()
    
    # Reset to clear previous data safely
    try:
        client.reset()
    except Exception as e:
        print(f"Warning: Could not reset client: {e}")
        # If reset fails, we might just have to continue. 
        # But usually it works if allow_reset=True

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        client=client,
        collection_name="rag_collection"
    )
    return vectorstore

def get_vector_store(provider="openai", embedding_model_name=None):
    """
    Loads the existing vector store.
    Must use the same embedding model that was used to create it!
    
    Args:
        provider: "openai" or "huggingface"
        embedding_model_name: Optional model name
    """
    embeddings = get_embeddings(provider, embedding_model_name)
    
    if os.path.exists(VECTOR_DB_PATH):
        client = get_chroma_client()
        return Chroma(
            client=client,
            collection_name="rag_collection",
            embedding_function=embeddings
        )
    return None
