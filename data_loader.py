from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class DocumentChunk:
    text: str
    metadata: Dict[str, Any]


def load_corpus_from_dir(base_dir: str, chunk_size: int, chunk_overlap: int,
                         supported_ext={".pdf", ".txt", ".docx"}) -> List[DocumentChunk]:
    base_path = Path(base_dir)
    if not base_path.exists():
        print(f"Corpus directory does not exist: {base_dir}")
        return []
    
    paths: List[str] = []
    for p in base_path.rglob("*"):
        if p.is_file() and p.suffix.lower() in supported_ext:
            paths.append(str(p))

    if not paths:
        return []

    return load_and_split_files(paths, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def load_and_split_files(file_paths: List[str], chunk_size: int, chunk_overlap: int) -> List[DocumentChunk]:
    docs_raw = []

    def _make_loader(path: str):
        p = Path(path)
        suffix = p.suffix.lower()
        
        if suffix == ".pdf":
            return PyPDFLoader(path)
        if suffix == ".docx":
            return Docx2txtLoader(path)
        if suffix == ".txt":
            return TextLoader(path, encoding="utf-8")
        
        raise ValueError(f"Unsupported file type: {suffix} ({path})")
    
    for path in file_paths:
        try:
            loader = _make_loader(path)
        except ValueError:
            continue
        
        try:
            docs_raw.extend(loader.load())
        except Exception as e:
            print(f"Failed to load file {path}: {e}")

    if not docs_raw:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    split_docs = splitter.split_documents(docs_raw)

    chunks: List[DocumentChunk] = []
    for i, d in enumerate(split_docs):
        meta_data = dict(d.metadata or {})
        meta_data["chunk_id"] = i
        chunks.append(DocumentChunk(text=d.page_content, metadata=meta_data))
    
    return chunks