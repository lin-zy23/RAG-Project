import re
from collections import defaultdict
from typing import Callable, Dict, List

from config import Config
from rag.agentic_rag import answer_with_agentic_rag
from rag.traditional_rag import answer_with_traditional_rag
from tools import build_default_rag_tool
from .tasks import TASKS, Task


def llm_judge_score(question: str, answer: str, reference: str) -> float:
    if not answer:
        return 0.0
    
    client = Config.get_openai_client()
    
    prompt = (
        f"你是一位公正的阅卷老师。请根据【问题】和【参考答案】，对【考生回答】进行评分。\n"
        f"满分 10 分，最低 0 分。\n\n"
        f"【问题】：{question}\n"
        f"【参考答案】：{reference}\n"
        f"【考生回答】：{answer}\n\n"
        f"评分标准：\n"
        f"1. 准确性：回答是否包含参考答案中的关键事实和数值？\n"
        f"2. 无幻觉：考生回答中是否包含错误或捏造的信息？\n"
        f"3. 若参考答案缺少必要信息，可以结合你的已有知识进行评判。\n\n"
        f"4. 只要意思正确，措辞可以不同。\n\n"
        f"请仅输出一个 0 到 10 之间的数字（可以是小数），不要输出任何解释或额外的文字。"
    )

    try:
        response = client.chat.completions.create(
            model=Config.EVALUATION_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            extra_body={"enable_thinking": False}
        )
        content = response.choices[0].message.content.strip()
        
        match = re.search(r"(\d+(\.\d+)?)", content)
        if match:
            score = float(match.group(1))
            return min(max(score, 0.0), 10.0)
        else:
            print(f"[Eval Warning] No valid score in response: {content}")
            return 5.0
            
    except Exception as e:
        print(f"[Eval Error]: {e}")
        return 5.0


def evaluate_systems(
    rag_answer_fn: Callable[[str], str],
    agent_answer_fn: Callable[[str], str],
    tasks: List[Task] = TASKS,
) -> None:
    stats: Dict[str, Dict[str, List[int]]] = defaultdict(
        lambda: {"rag": [], "agent": []}
    )
    
    print(f"===== Start evaluation (Model: {Config.EVALUATION_MODEL}) =====")
    
    for t in tasks:
        print(f"\n=== Task {t.id} | category = {t.category} ===")
        print(f"Q: {t.question}")
        
        rag_answer = rag_answer_fn(t.question)
        agent_answer = agent_answer_fn(t.question)
        
        print("\n[Traditional RAG]")
        print(rag_answer)
        print("\n[Agentic RAG]")
        print(agent_answer)
        
        rag_score = llm_judge_score(t.question, rag_answer, t.reference)
        agent_score = llm_judge_score(t.question, agent_answer, t.reference)
        
        stats["overall"]["rag"].append(rag_score)
        stats["overall"]["agent"].append(agent_score)
        stats[t.category]["rag"].append(rag_score)
        stats[t.category]["agent"].append(agent_score)
        
        print(
            f"\nScore：[Traditional RAG]={rag_score:.1f} [Agentic RAG]={agent_score:.1f}"
        )
    
    print("\n\n===== 评测汇总 =====")
    print(f"{'Category':8} | {'Traditional RAG':15} | {'Agentic RAG':15}")
    print("-" * 50)
    
    for category, d in stats.items():
        rag_scores, agent_scores = d["rag"], d["agent"]
        rag_rate = sum(rag_scores) / len(rag_scores) if rag_scores else 0.0
        agent_rate = sum(agent_scores) / len(agent_scores) if agent_scores else 0.0
        
        print(
            f"{category:8} | "
            f"{rag_rate:15.1f} | "
            f"{agent_rate:15.1f}"
        )


def main():
    rag_tool = build_default_rag_tool()

    def rag_fn(q: str) -> str:
        ans, _ = answer_with_traditional_rag(q, rag_tool)
        return ans
    
    def agent_fn(q: str) -> str:
        ans, _ = answer_with_agentic_rag(q, rag_tool)
        return ans
    
    evaluate_systems(rag_fn, agent_fn)


if __name__ == "__main__":
    main()