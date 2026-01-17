from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEndpoint
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import os

def get_llm(provider="openai", model_name=None, temperature=0.7):
    """
    Returns the LLM instance based on provider.
    
    Args:
        provider: "openai" or "gemini"
        model_name: Model name (defaults based on provider)
        temperature: Temperature setting
    """
    if provider == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Google API Key is missing. Please provide it in the sidebar.")
        
        if model_name is None:
            model_name = "gemini-2.5-flash-lite"
        
        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            google_api_key=api_key
        )
    elif provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("Groq API Key is missing. Please provide it in the sidebar.")
        
        if model_name is None:
            model_name = "llama3-70b-8192"
            
        return ChatGroq(
            model=model_name,
            temperature=temperature,
            api_key=api_key
        )
    elif provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OpenRouter API Key is missing. Please provide it in the sidebar.")
            
        if model_name is None:
            model_name = "openai/gpt-3.5-turbo" # Default placeholder, user really should choose
            
        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1"
        )
    elif provider == "huggingface":
        api_key = os.getenv("HUGGINGFACEHUB_API_TOKEN")
        if not api_key:
            raise ValueError("HuggingFace API Token is missing. Please provide it in the sidebar.")
            
        if model_name is None:
            model_name = "mistralai/Mixtral-8x7B-Instruct-v0.1"
            
        return HuggingFaceEndpoint(
            repo_id=model_name,
            temperature=temperature,
            huggingfacehub_api_token=api_key
        )
    elif provider == "ollama":
        if model_name is None:
            model_name = "tinyllama:latest"
        
        return ChatOllama(
            model=model_name,
            temperature=temperature
        )
    else:  # openai
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API Key is missing. Please provide it in the sidebar.")
        
        if model_name is None:
            model_name = "gpt-4o"
        
        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            streaming=True,
            api_key=api_key
        )

def format_docs(docs):
    """Format documents for the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)

def create_rag_chain(retriever, provider="openai", llm_model_name=None, temperature=0.7):
    """
    Creates the RAG chain using LCEL (LangChain Expression Language).
    
    Args:
        retriever: The retriever object
        provider: "openai" or "gemini"
        llm_model_name: Optional model name override
        temperature: Temperature setting
    """
    llm = get_llm(provider, llm_model_name, temperature=temperature)
    
    prompt = ChatPromptTemplate.from_template("""
    Answer the following question based only on the provided context:

    <context>
    {context}
    </context>

    Question: {question}
    """)

    # Create the chain using LCEL
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain
