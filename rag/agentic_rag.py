import json
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from config import Config
from tools import RagTool, run_python_code, web_search


def _get_agent_tools_schema() -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "rag_retrieve",
                "description": "从本地向量检索库中检索与问题相关的文档片段。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "用于检索的查询内容，通常是用户的问题或其子问题。",
                        },
                        "recall_k": {
                            "type": "integer",
                            "description": "召回文档条数。",
                            "minimum": 1,
                            "maximum": 50,
                        },
                        "rerank_k": {
                            "type": "integer",
                            "description": "用于重排的候选数目，0 表示不重排。",
                            "minimum": 0,
                            "maximum": 20,
                        },
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "python_run",
                "description": "在独立 Python 子进程中执行代码，用于数值计算、数据分析等。请务必打印最终结果。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "要执行的 Python 代码字符串，请在末尾通过 print 输出结果。",
                        }
                    },
                    "required": ["code"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "通过 Web 搜索获取实时信息或外部知识。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "搜索用的查询语句。",
                        },
                        "num_results": {
                            "type": "integer",
                            "description": "最多返回多少条搜索结果摘要，建议不少于3。",
                            "minimum": 3,
                            "maximum": 10,
                        },
                    },
                    "required": ["query"],
                },
            },
        },
    ]


def answer_with_agentic_rag(
    question: str,
    rag_tool: RagTool,
    max_steps: int = 6,
    recall_k: int = 10,
    rerank_k: int = 5,
    history: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, Dict[str, Any]]:    
    system_prompt = (
        "你是一个智能助手。你可以通过调用函数（Tools）来获取外部信息或执行计算。\n\n"
        "请遵循以下原则：\n"
        "1. 不要尝试在回复中模拟或打印工具调用的 JSON 格式，必须通过真正的 Function Call 协议触发工具。\n"
        "2. 问题涉及本地知识库检索时，先调用 rag_retrieve；\n"
        "3. 需要数值计算时调用 python_run；\n"
        "4. 需要联网搜索获取实时信息时调用 web_search；\n"
        "5. 可以多次调用不同工具，逐步推理，直到得到足够信息后，用中文给出清晰的最终回答。"
    )
    
    trace: Dict[str, Any] = {"steps": []}
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
    ]
    
    if history:
        for msg in history:
            messages.append({"role": msg["role"], "content": msg["content"]})
    
    messages.append({"role": "user", "content": question})
    
    client: OpenAI = Config.get_openai_client()
    tools_schema = _get_agent_tools_schema()
    
    for step in range(max_steps):
        response = client.chat.completions.create(
            model=Config.LLM_MODEL,
            messages=messages,
            tools=tools_schema,
            tool_choice="auto",
            temperature=0.2,
            extra_body={"enable_thinking": False},
        )

        msg = response.choices[0].message
        tool_calls = msg.tool_calls
        
        if tool_calls:
            assistant_message = {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [],
            }
            
            for tool in tool_calls:
                call_dict = {
                    "id": tool.id,
                    "type": "function",
                    "function": {
                        "name": tool.function.name,
                        "arguments": tool.function.arguments,
                    },
                }
                assistant_message["tool_calls"].append(call_dict)
            
            messages.append(assistant_message)
            
            for tool in tool_calls:
                func_name = tool.function.name
                raw_args = tool.function.arguments or "{}"
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {}
                
                if func_name == "rag_retrieve":
                    query = args.get("query") or question
                    docs = rag_tool.retrieve(
                        query,
                        recall_k=recall_k,
                        rerank_k=rerank_k,
                    )
                    tool_output = rag_tool.format_docs_for_prompt(docs)

                elif func_name == "python_run":
                    code = args.get("code", "")
                    tool_output = run_python_code(code)
                
                elif func_name == "web_search":
                    q = args.get("query") or question
                    num_results = int(args.get("num_results") or 5)
                    tool_output = web_search(q, num_results=num_results)
                
                else:
                    tool_output = f"[Unknown Tool: {func_name}]"
                
                trace["steps"].append(
                    {
                        "tool_name": func_name,
                        "tool_args": args,
                        "tool_output": tool_output,
                    }
                )
                
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool.id,
                        "name": func_name,
                        "content": tool_output,
                    }
                )
            
            continue
        
        final_answer = msg.content
        messages.append({"role": "assistant", "content": final_answer})
        
        return final_answer, trace
    
    fallback = f"[Agent 思考超限，请尝试重新提问或简化问题。]"
    
    return fallback, trace