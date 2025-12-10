from typing import List, Dict, Any

from config import Config
from data_loader import load_corpus_from_dir
from rag.agentic_rag import answer_with_agentic_rag
from rag.traditional_rag import answer_with_traditional_rag
from tools import RagTool
from vector_store import VectorStore


MODE = "Agentic RAG"  # Options: "Traditional RAG" or "Agentic RAG"

def build_rag_tool() -> RagTool:
    base_chunks = load_corpus_from_dir(
        base_dir=Config.BASE_CORPUS_DIR,
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
    )

    vs = VectorStore(Config.EMBEDDING_MODEL, Config.RERANK_MODEL)
    if base_chunks:
        vs.add_documents(base_chunks)

    return RagTool(vs)


def print_trace(trace: Dict[str, Any]) -> None:
    if not trace:
        return

    steps = trace.get("steps", [])
    if not steps:
        return
    
    print("\n================= Steps =================")
    for i, step in enumerate(steps, 1):
        tool_name = step.get("tool_name", "unknown")
        tool_args = step.get("tool_args", {})
        tool_output = step.get("tool_output", "")
        
        print(f"\n[Step {i}] Tool：{tool_name}")
        
        print("\n[Args]")
        print(tool_args)
        
        print("\n[Output]")
        if len(tool_output) > 1000:
            print(tool_output[:1000] + " ... [truncated]")
        else:
            print(tool_output)
    print("\n===========================================\n")


def main():
    rag_tool = build_rag_tool()    
    
    print(f"当前模式：{MODE}")
    print("（输入 exit 退出）")
    print()
    
    history: List[Dict[str, Any]] = []

    while True:
        user_q = input("User: ").strip()
        if not user_q:
            continue
        if user_q.lower() == "exit":
            break
        
        history.append(
            {
                "role": "user",
                "content": user_q,
            }
        )
        
        if MODE == "Traditional RAG":
            answer, context = answer_with_traditional_rag(
                user_q,
                rag_tool,
                recall_k=Config.TOP_K_RECALL,
                rerank_k=Config.TOP_K_RERANK,
                history=history,
            )
            
            trace = {
                "steps": [
                    {
                        "tool_name": "rag_retrieve",
                        "tool_args": {
                            "query": user_q,
                            "top_k": Config.TOP_K_RECALL,
                            "rerank_k": Config.TOP_K_RERANK,
                        },
                        "tool_output": context[:1000] if context else "",
                    }
                ]
            }
            system_name = "Traditional RAG"
        
        elif MODE == "Agentic RAG":
            answer, trace = answer_with_agentic_rag(
                user_q,
                rag_tool,
                recall_k=Config.TOP_K_RECALL,
                rerank_k=Config.TOP_K_RERANK,
                history=history,
            )
            system_name = "Agentic RAG"
        
        print_trace(trace)        
        print(f"Assistant：{answer}\n")
        
        history.append(
            {
                "role": "assistant",
                "content": answer,
                "trace": trace,
                "system": system_name,
            }
        )


if __name__ == "__main__":
    main()