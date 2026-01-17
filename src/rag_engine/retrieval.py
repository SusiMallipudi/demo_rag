from typing import List, Any
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma

def get_retriever(
    vectorstore: Chroma, 
    strategy: str = "Similarity", 
    top_k: int = 4
) -> Any:
    """
    Returns a configured retriever object from the vector store.
    """
    
    if strategy == "MMR":
        return vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": top_k, "fetch_k": top_k * 2}
        )
    elif strategy == "Similarity Score Threshold":
        # Default threshold 0.7 (score is often retrieval relevance, depends on model. OpenAI is cosine sim)
        return vectorstore.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"score_threshold": 0.5, "k": top_k}
        )
    else:
        # Default Similarity
        return vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k}
        )

def retrieve_documents_manual(
    vectorstore: Chroma, 
    query: str, 
    strategy: str = "Similarity", 
    top_k: int = 4
) -> List[Document]:
    """
    Manual retrieval for inspection purposes (returns list of docs).
    """
    retriever = get_retriever(vectorstore, strategy, top_k)
    return retriever.invoke(query)
