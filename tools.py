import subprocess
import sys
from typing import Any, Dict, List, Tuple

import requests

from config import Config
from data_loader import DocumentChunk, load_and_split_files, load_corpus_from_dir
from vector_store import VectorStore


class RagTool:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
    
    def index_base_corpus(self) -> int:
        chunks = load_corpus_from_dir(
            base_dir = Config.BASE_CORPUS_DIR,
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
        )
        if not chunks:
            print("Basic corpus not found.")
        
        self.vector_store.add_documents(chunks)
    
    def add_files(self, file_paths: List[str]) -> int:
        chunks: List[DocumentChunk] = load_and_split_files(file_paths)
        if not chunks:
            return 0
        
        return self.vector_store.add_documents(chunks)
    
    def retrieve(self, query: str, recall_k: int = 5, rerank_k: int = 3) -> List[Dict[str, Any]]:
        return self.vector_store.search(query, recall_k=recall_k, rerank_k=rerank_k)
    
    @staticmethod
    def format_docs_for_prompt(docs: List[Dict[str, Any]], max_chars: int = 8000) -> str:
        parts = []
        total_len = 0
        
        for i, d in enumerate(docs):
            header = f"[片段 {i + 1} | score={d.get('rerank_score', d.get('score')):.3f}]\n"
            text = str(d.get("text", "")).strip()
            block = header + text + "\n\n"
            
            if total_len + len(block) > max_chars:
                break
            
            parts.append(block)
            total_len += len(block)
        
        if not parts:
            return "（未检索到相关文档片段）"
        
        return "".join(parts)


def build_default_rag_tool() -> RagTool:
    vs = VectorStore(Config.EMBEDDING_MODEL, Config.RERANK_MODEL)
    tool = RagTool(vs)
    tool.index_base_corpus()
    
    return tool


DANGEROUS_PATTERNS = [
    # 操作系统 / 系统命令
    "import os",
    "from os import",
    "os.system",
    "os.popen",
    "os.spawn",
    
    # 子进程 / 执行命令
    "import subprocess",
    "from subprocess import",
    "subprocess.run",
    "subprocess.popen",
    "popen(",
    
    # 文件/目录破坏操作
    "import shutil",
    "from shutil import",
    "shutil.rmtree",
    "os.remove(",
    "os.rmdir(",
    
    # 自修改 / 动态执行
    "eval(",
    "exec(",
    "compile(",
    "__import__(",
    
    # 网络访问（统一交给 web_search 工具，不在 python 工具中执行）
    "import requests",
    "from requests import",
    "import httpx",
    "from httpx import",
    "import urllib",
    "from urllib import",
    "import socket",
    "from socket import",
    
    # 常见危险命令字样
    "rm -rf",
    "del /f",
]


def _check_code_safe(code: str) -> Tuple[bool, str]:
    """
    对待执行的 code 做一个非常简单的黑名单扫描。
    返回 (是否安全, 命中的危险片段说明 / 空字符串)。
    """
    lower_code = code.lower()
    for pattern in DANGEROUS_PATTERNS:
        if pattern in lower_code:
            return False, pattern
    return True, ""


def run_python_code(code: str, timeout: float = 5.0) -> str:
    is_safe, bad_pattern = _check_code_safe(code)
    if not is_safe:
        return (
            "[安全策略拦截] 检测到潜在危险代码，已拒绝执行。\n"
            f"命中的禁止片段：'{bad_pattern}'\n"
        )
    
    header = (
        "import numpy as np\n"
        "import math\n"
        "import statistics\n"
        "from pathlib import Path\n"
        "import json\n"
        "import sys\n\n"
    )
    final_code = header + code

    try:
        result = subprocess.run(
            [sys.executable, "-u", "-c", final_code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"[Python 子进程超时]"

    stdout = result.stdout or ""
    stderr = result.stderr or ""

    if result.returncode != 0:
        return f"[Python 执行出错，returncode={result.returncode}]\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    
    stdout = stdout.strip()
    if not stdout:
        return "[Python 执行完成，但未检测到输出]"
    
    return stdout


def web_search(query: str, num_results: int = 5) -> str:
    headers = {
        "X-API-KEY": Config.SERPER_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {
        "q": query,
        "num": num_results,
    }

    try:
        response = requests.post(
            Config.SERPER_API_URL,
            headers=headers,
            json=payload,
            timeout=10,
        )
    except requests.RequestException as e:
        return f"Web 搜索请求失败: {e}"
    
    if response.status_code != 200:
        status = response.status_code
        try:
            err_data = response.json()
            err_msg = err_data.get("error", err_data)
        except Exception:
            err_msg = response.text[:200]
        
        if status == 401:
            return "[Web 搜索失败] API Key 无效或未配置(SERPER_API_KEY)。"
        elif status == 429:
            return "[Web 搜索失败] 请求频率超出限制，请稍后重试。"
        elif status == 400:
            return f"[Web 搜索失败] 请求格式有误：{err_msg}"
        elif status >= 500:
            return "[Web 搜索失败] 服务器暂时不可用，请稍后再试。"
        else:
            return f"[Web 搜索失败] 状态码 {status}：{err_msg}"
    
    data = response.json()
    organic: List[dict] = data.get("organic", []) or []

    lines: List[str] = []
    for item in organic[:num_results]:
        title = item.get("title", "").strip()
        snippet = item.get("snippet", "").strip()
        link = item.get("link", "").strip()
        
        part = f"Title: {title}\nSnippet: {snippet}\nLink: {link}"
        lines.append(part)

    if not lines:
        return "Web 搜索没有返回有效结果。"

    return "\n\n".join(lines)