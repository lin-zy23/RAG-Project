from dataclasses import dataclass
from typing import List


@dataclass
class Task:
    id: str
    category: str  # doc / numeric / web / multi
    question: str
    reference: str


TASKS: List[Task] = [
    # --- 文档检索类 ---
    Task(
        id="doc_1",
        category="doc",
        question="根据作业与考核方式，回答这门课程的最终成绩是如何构成的？各项占比是多少？",
        reference="课程考核成绩由三部分构成：1. 课堂出席（10分）；2. 平时作业（55分）；3. 期末大作业（35分）。"
    ),
    
    # --- 数值计算类 ---
    Task(
        id="num_3",
        category="numeric",
        question=(
            "设矩阵\n"
            "A = [[2, -1, 0], [-1, 2, -1], [0, -1, 2]],\n"
            "T = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]。\n"
            "判断矩阵 T^{-1} A T 是否可逆；若可逆，求出其全部特征值；"
            "若不可逆，则求出其全部奇异值。"
        ),
        reference=(
            "T^{-1} A T 可逆。\n"
            "T^{-1} A T 的全部特征值为：λ1 = 2 - √2 ≈ 0.5858，λ2 = 2.0000，λ3 = 2 + √2 ≈ 3.4142。\n"
        )
    ),
    
    # --- 实时搜索类 ---
    Task(
        id="web_new_5",
        category="web",
        question="2025年OpenAI开发者大会（DevDay）宣布了哪些新模型或工具？请简单介绍至少2项内容。",
        reference=(
            "GPT-5 Pro：提供更强的推理能力。\n",
            "Sora 2：在物理逻辑、画面一致性及真实感上实现了显著提升。\n",
            "AgentKit：可构建与部署智能体 (agent) 的开发套件。\n",
            "Apps SDK：允许开发者为 ChatGPT 创建具有 UI、逻辑、状态管理的独立应用。\n",
            "答出以上内容中的两项即可。",
        ),
    ),
]