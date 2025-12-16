import os

import streamlit as st

from config import Config
from data_loader import load_corpus_from_dir, load_and_split_files
from rag.agentic_rag import answer_with_agentic_rag
from rag.traditional_rag import answer_with_traditional_rag
from tools import RagTool
from vector_store import VectorStore


st.set_page_config(page_title="Agentic RAG", layout="wide")
st.title("🤖 AI Assistant")


if "rag_tool" not in st.session_state:
    base_chunks = load_corpus_from_dir(
        base_dir=Config.BASE_CORPUS_DIR,
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
    )
    
    vs = VectorStore(Config.EMBEDDING_MODEL, Config.RERANK_MODEL)
    if base_chunks:
        vs.add_documents(base_chunks)
    
    st.session_state.rag_tool = RagTool(vs)

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


with st.sidebar:
    st.header("⚙️ Configuration")

    system_type = st.radio(
        "Select System:",
        ("Traditional RAG", "Agentic RAG"),
        help="Traditional RAG：单轮检索；Agentic RAG：多轮工具调用。",
    )

    st.markdown("---")
    
    uploaded_files = st.file_uploader(
        "📚 Upload Files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )
    
    if uploaded_files:
        with st.spinner("Processing files..."):
            new_files = [file for file in uploaded_files if file.name not in st.session_state.uploaded_files]
            
            if new_files:
                local_paths = []
                for file in new_files:
                    file_path = os.path.join(Config.UPLOAD_DIR, file.name)
                    with open(file_path, "wb") as f:
                        f.write(file.read())
                    local_paths.append(str(file_path))
                
                chunks = load_and_split_files(
                    local_paths,
                    chunk_size=Config.CHUNK_SIZE,
                    chunk_overlap=Config.CHUNK_OVERLAP,
                )
                
                st.session_state.rag_tool.vector_store.add_documents(chunks)
                for file in new_files:
                    st.session_state.uploaded_files.append(file.name)
                
                st.success(f"Successfully loaded {len(new_files)} file(s)!")
    
    st.markdown("---")
    
    if st.button("🗑️ Clear History"):
        st.session_state.chat_history = []
        st.success("Chat history cleared.")
        st.rerun()


for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            st.markdown(f"**🤖 {msg['system']}：**")
            
            trace = msg.get("trace")
            if trace:
                with st.expander("Details", expanded=False):
                    for i, step in enumerate(trace.get("steps", [])):
                        st.markdown(f"**[Step {i+1}] Tool：{step['tool_name']}**")
                        st.json(step.get("tool_args", {}))
                        st.text(step.get("tool_output", ""))
            
            st.markdown(msg["content"])


if prompt := st.chat_input("Ask a question..."):
    st.chat_message("user").markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner(f"Thinking using {system_type}..."):
    
            if system_type == "Traditional RAG":
                answer, context = answer_with_traditional_rag(
                    prompt,
                    st.session_state.rag_tool,
                    recall_k=Config.TOP_K_RECALL,
                    rerank_k=Config.TOP_K_RERANK,
                    history=st.session_state.chat_history,
                )
                
                trace = {
                    "steps": [
                        {
                            "tool_name": "rag_retrieve",
                            "tool_args":{
                                "query": prompt,
                                "top_k": Config.TOP_K_RECALL,
                                "rerank_k": Config.TOP_K_RERANK
                            },
                            "tool_output": context,
                        }
                    ]
                }
            
            elif system_type == "Agentic RAG":
                answer, trace = answer_with_agentic_rag(
                    prompt,
                    st.session_state.rag_tool,
                    recall_k=Config.TOP_K_RECALL,
                    rerank_k=Config.TOP_K_RERANK,
                    history=st.session_state.chat_history,
                )
            
            if trace:
                with st.expander("Details", expanded=False):
                    for i, step in enumerate(trace.get("steps", [])):
                        st.markdown(f"**[Step {i+1}] Tool：{step['tool_name']}**")
                        st.json(step.get("tool_args", {}))
                        st.text(step.get("tool_output", ""))
            
            st.markdown(answer)
    
    st.session_state.chat_history.append(
        {
            "role": "user",
            "content": prompt,
        }
    )
    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": answer,
            "trace": trace,
            "system": system_type,
        }
    )
