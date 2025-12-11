# 📚 Traditional RAG vs Agentic RAG

> * **Traditional RAG**：单次检索 + 文档增强 + 回答
> * **Agentic RAG**：多轮自主规划 + 工具调用（本地检索 / Python 计算 / Web 搜索）

![](assets/pipeline.png)

## 📁 项目结构

```
rag_project
├── data/
│   ├── base_corpus/        # 内置默认知识库
│   └── uploads/            # 用户上传文件存放目录
├── evaluation/             # 自动化评测模块
│   ├── evaluator.py
│   └── tasks.py
├── rag/
│   ├── agentic_rag.py      # Agentic RAG（多轮工具调用）
│   └── traditional_rag.py  # Traditional RAG（单轮检索）
├── app_streamlit.py        # Streamlit 可视化界面
├── config.py               # 全局配置（模型、路径、参数等）
├── data_loader.py          # 文档加载与切分
├── main.py                 # CLI 交互入口
├── tools.py                # 各类工具（检索、Python 计算、Web 搜索等）
├── vector_store.py         # 向量库（Embedding / FAISS / CrossEncoder）
└── requirements.txt        # 环境依赖
```

## 📥 克隆仓库

```bash
git clone https://github.com/lin-zy23/RAG-Project.git
cd RAG-Project
```

## 📦 安装依赖

```bash
# 创建并激活 conda 环境
conda create -n agenticrag python=3.10 -y
conda activate agenticrag

# 安装依赖
pip install -r requirements.txt
```

## 🔑 配置环境变量

项目依赖：
* **Paratera OpenAI 兼容 API**（用于大模型推理）
* **Serper API**（用于 Web 搜索工具）

### Linux / macOS

```bash
export OPENAI_API_KEY="你的key"
export SERPER_API_KEY="你的key"
```

### Windows（PowerShell）

```powershell
setx OPENAI_API_KEY "你的key"
setx SERPER_API_KEY "你的key"
```

## 🚀 启动项目

### 启动 Web UI（Streamlit）

```bash
streamlit run app_streamlit.py
```

### 启动 CLI 模式

```bash
python main.py
```

## 🎯 项目亮点

### ✔️ 完整 RAG Pipeline

实现 文档加载 → 切分 → Embedding → FAISS 索引 → 重排 → 生成 全流程。

### ✔️ Agentic 能力

支持智能体工具调用：
* 📄 本地向量库检索
* 🔢 Python 数值计算
* 🌐 Web 搜索

通过调用外部工具与多轮推理，初步胜任复杂任务。

### ✔️ 可视化界面

基于 Streamlit 的 UI 页面：
* 聊天记录展示
* 工具调用链 Trace
* 文件上传动态扩展知识库

### ✔️ 自动评测框架

可通过多类别任务集评估效果差异。


## 📄 许可证

本项目基于 Apache License 2.0 开源，详见 [LICENSE](LICENSE) 文件。
