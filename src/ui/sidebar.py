import streamlit as st
import os

def render_sidebar():
    with st.sidebar:
        st.title("⚙️ RAG Config")
        
        # API Keys
        with st.expander("API Keys", expanded=True):
            # LLM Provider Selection
            llm_provider = st.selectbox(
                "LLM Provider",
                ["OpenAI", "Google Gemini", "Groq", "OpenRouter", "HuggingFace API", "Ollama (Local)"],
                index=0
            )
            
            if llm_provider == "OpenAI":
                openai_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
                if openai_key:
                    os.environ["OPENAI_API_KEY"] = openai_key
            elif llm_provider == "Google Gemini":  # Google Gemini
                google_key = st.text_input("Google API Key", type="password", value=os.getenv("GOOGLE_API_KEY", ""))
                if google_key:
                    os.environ["GOOGLE_API_KEY"] = google_key
            elif llm_provider == "Groq":
                groq_key = st.text_input("Groq API Key", type="password", value=os.getenv("GROQ_API_KEY", ""))
                if groq_key:
                    os.environ["GROQ_API_KEY"] = groq_key
            elif llm_provider == "OpenRouter":
                or_key = st.text_input("OpenRouter API Key", type="password", value=os.getenv("OPENROUTER_API_KEY", ""))
                if or_key:
                    os.environ["OPENROUTER_API_KEY"] = or_key
            elif llm_provider == "HuggingFace API":
                hf_key = st.text_input("HuggingFace API Token", type="password", value=os.getenv("HUGGINGFACEHUB_API_TOKEN", ""))
                if hf_key:
                    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_key
            
            langsmith_key = st.text_input("LangChain API Key (Optional)", type="password", value=os.getenv("LANGCHAIN_API_KEY", ""))
            langchain_project = st.text_input("LangChain Project", value=os.getenv("LANGCHAIN_PROJECT", "rag-playground"))
            
            if langsmith_key:
                os.environ["LANGCHAIN_API_KEY"] = langsmith_key
            if langchain_project:
                os.environ["LANGCHAIN_TRACING_V2"] = "true"
                os.environ["LANGCHAIN_PROJECT"] = langchain_project

        st.divider()

        # Ingestion
        st.subheader("Ingestion")
        uploaded_file = st.file_uploader("Upload Document", type=["pdf", "txt", "docx"])
        
        chunk_strategy = st.selectbox(
            "Chunking Strategy", 
            ["Recursive Character", "Character", "Token"],
            index=0
        )
        
        chunk_size = st.slider("Chunk Size", 500, 4000, 1000, 100)
        chunk_overlap = st.slider("Chunk Overlap", 0, 500, 100, 50)
        
        # Embedding Model Selection
        st.caption("**Embedding Model**")
        embedding_provider = st.selectbox(
            "Embedding Provider",
            ["HuggingFace (Local - Free)", "OpenAI"],
            index=0,
            help="HuggingFace runs locally and is free. OpenAI requires API key but may have better quality."
        )

        st.divider()

        # Retrieval
        st.subheader("Retrieval")
        retrieval_strategy = st.selectbox(
            "Retrieval Strategy",
            ["Similarity", "MMR", "Similarity Score Threshold"],
            index=0
        )
        
        top_k = st.slider("Top-K Retrieved", 1, 20, 4)

        st.divider()
        st.subheader("Generation")
        temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1, help="Higher values make output more creative, lower values make it more deterministic.")


        return {
            "llm_provider": llm_provider.lower().replace(" ", "_"),  # "openai" or "google_gemini"
            "embedding_provider": "huggingface" if "HuggingFace" in embedding_provider else "openai",
            "uploaded_file": uploaded_file,
            "chunk_strategy": chunk_strategy,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "retrieval_strategy": retrieval_strategy,
            "top_k": top_k,
            "temperature": temperature
        }
