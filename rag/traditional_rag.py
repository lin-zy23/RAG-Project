from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from config import Config
from tools import RagTool


def answer_with_traditional_rag(
    question: str,
    rag_tool: RagTool,
    recall_k: int = 10,
    rerank_k: int = 5,
    history: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, Optional[List[Dict[str, Any]]]]:    
    docs = rag_tool.retrieve(question, recall_k=recall_k, rerank_k=rerank_k)
    context = rag_tool.format_docs_for_prompt(docs)
    
    system_prompt = (
        "你是一个智能聊天助手，具备一定的通识和专业知识，同时可以利用提供的文档片段。\n"
        "请遵循以下原则：\n"
        "1. 优先使用文档片段中的信息作答；\n"
        "2. 如果文档片段信息不足以回答问题，可以结合你已有的常识和专业知识补充说明；\n"
        "3. 如果文档内容与常识或你已有知识明显矛盾，请指出矛盾并给出你认为更合理的判断；\n"
        "4. 若文档完全无关或没有提供有用信息，则直接基于你的已有知识回答。"
    )

    user_prompt = (
        "请你查阅下面给出的文档片段，若文档内容提供了对当前问题有用的信息，请尽量先引用/概括文档中的关键信息，再视情况补充你自己的知识。\n\n"
        f"当前问题：{question}\n\n"
        f"相关文档片段：\n{context}\n"
        "请用中文给出清晰、简明但有必要细节的回答，若有使用到的文档信息请注明，否则无需提及任何文档相关内容。"
    )
    
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
    ]
    
    if history:
        for msg in history:
            messages.append({"role": msg["role"], "content": msg["content"]})
    
    messages.append({"role": "user", "content": user_prompt})
    
    client: OpenAI = Config.get_openai_client()
    response = client.chat.completions.create(
        model=Config.LLM_MODEL,
        messages=messages,
        temperature=0.2,
        extra_body={"enable_thinking": False},
    )

    answer = response.choices[0].message.content
    
    return answer, context