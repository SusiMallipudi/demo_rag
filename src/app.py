import streamlit as st
import sys
import os
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from ui.sidebar import render_sidebar
from utils.logger import StreamlitLogHandler, setup_logger
from rag_engine.ingestion import load_document, split_documents
from rag_engine.vector_store import create_vector_store, get_vector_store
from rag_engine.retrieval import get_retriever, retrieve_documents_manual
from rag_engine.generation import create_rag_chain
from langchain_core.messages import AIMessage, HumanMessage

# Setup logging
setup_logger()

# Load env vars
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="RAG Playground", layout="wide")

def main():
    st.title("🧠 RAG Playground")
    st.markdown("Experiment with different Retrieval-Augmented Generation strategies.")

    # Render Sidebar and get configs
    config = render_sidebar()

    # Session State for Vector Store
    if "vector_store_ready" not in st.session_state:
        st.session_state["vector_store_ready"] = False
        
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Main Layout: 2 Columns (Chat | Inspector)
    col1, col2 = st.columns([3, 2])

    # === File Processing Logic ===
    file_processed_key = f"processed_{config['uploaded_file'].name if config['uploaded_file'] else 'none'}_{config['chunk_strategy']}_{config['chunk_size']}_{config['chunk_overlap']}"
    
    if config["uploaded_file"] is not None: 
        # Checking if we need to re-process headers or file change
        # Simple check: if current config key differs from stored
        if st.session_state.get("last_processed_config") != file_processed_key:
            with st.spinner("Processing document... (Ingesting & Embedding)"):
                try:
                    # 1. Load
                    documents = load_document(config["uploaded_file"])
                    st.toast(f"Loaded {len(documents)} pages/docs.")
                    
                    # 2. Split
                    chunks = split_documents(
                        documents, 
                        config["chunk_strategy"], 
                        config["chunk_size"], 
                        config["chunk_overlap"]
                    )
                    st.toast(f"Split into {len(chunks)} chunks.")
                    st.session_state["total_chunks"] = len(chunks) # for metrics
                    
                    # 3. Vector Store
                    create_vector_store(chunks, provider=config["embedding_provider"]) # Re-creates DB
                    st.session_state["vector_store_ready"] = True
                    st.session_state["last_processed_config"] = file_processed_key
                    st.session_state["embedding_provider"] = config["embedding_provider"]  # Store for retrieval
                    st.success("Ingestion Complete! You can now chat.")
                except Exception as e:
                    st.error(f"Error during ingestion: {str(e)}")
                    st.session_state["vector_store_ready"] = False


    with col1:
        st.subheader("Chat")
        
        # Display History
        for message in st.session_state.messages:
            role = "user" if isinstance(message, HumanMessage) else "assistant"
            with st.chat_message(role):
                st.markdown(message.content)

        if prompt := st.chat_input("Ask a question about your document..."):
            if not st.session_state["vector_store_ready"]:
                st.error("Please upload and process a document first.")
            else:
                # Add user message
                st.session_state.messages.append(HumanMessage(content=prompt))
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    message_placeholder = st.empty()
                    
                    try:
                        # Get components (re-initialized to pick up slider changes)
                        # Use stored embedding provider to ensure consistency
                        embedding_prov = st.session_state.get("embedding_provider", "huggingface")
                        vector_store = get_vector_store(provider=embedding_prov)
                        retriever = get_retriever(
                            vector_store, 
                            config["retrieval_strategy"], 
                            config["top_k"]
                        )
                        
                        # Create specific callback for this run if valid
                        run_callbacks = []
                        if "log_handler" in st.session_state:
                           run_callbacks.append(st.session_state["log_handler"])

                        # Map provider name
                        provider_map = {
                            "google_gemini": "gemini",
                            "openai": "openai",
                            "groq": "groq",
                            "openrouter": "openrouter",
                            "huggingface_api": "huggingface",
                            "ollama_(local)": "ollama"
                        }
                        provider = provider_map.get(config["llm_provider"], "openai")
                        
                        rag_chain = create_rag_chain(
                            retriever, 
                            provider=provider,
                            temperature=config["temperature"]
                        )
                        
                        # Execute - new chain returns string directly
                        response_text = rag_chain.invoke(
                            prompt,
                            config={"callbacks": run_callbacks}
                        )
                        
                        # Show result
                        message_placeholder.markdown(response_text)
                        st.session_state.messages.append(AIMessage(content=response_text))
                        
                        # Retrieve context separately for inspection
                        retrieved_docs = retrieve_documents_manual(
                            vector_store,
                            prompt,
                            config["retrieval_strategy"],
                            config["top_k"]
                        )
                        st.session_state["last_context"] = retrieved_docs

                    except Exception as e:
                        st.error(f"Error generating response: {str(e)}")


    with col2:
        st.subheader("Analysis & Logs")
        
        tab1, tab2, tab3 = st.tabs(["📝 Logs", "🔍 Context Inspector", "📊 Metrics"])
        
        with tab1:
            log_container = st.empty()
            # Initialize handler once or refresh it
            st.session_state["log_handler"] = StreamlitLogHandler(log_container)
            st.session_state["log_container"] = log_container
            st.caption("Live logs from LangChain will appear here.")

        with tab2:
            if "last_context" in st.session_state:
                st.write(f"**Retrieved {len(st.session_state['last_context'])} Chunks**")
                for i, doc in enumerate(st.session_state["last_context"]):
                    with st.expander(f"Chunk {i+1} (Source: {doc.metadata.get('source', 'unknown')})"):
                        st.text(doc.page_content)
                        st.json(doc.metadata)
            else:
                st.info("Ask a question to see retrieved chunks.")

        with tab3:
            if "total_chunks" in st.session_state:
                st.metric("Total Chunks in Index", st.session_state["total_chunks"])
            
            if config["uploaded_file"]:
                 st.json({
                    "Strategy": config["chunk_strategy"],
                    "Chunk Size": config["chunk_size"],
                    "Overlap": config["chunk_overlap"]
                })

if __name__ == "__main__":
    main()
