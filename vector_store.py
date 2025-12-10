from typing import Any, Dict, List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

from data_loader import DocumentChunk


class VectorStore:
    def __init__(self, embedding_model: str, rerank_model: str):
        self.embedding_model = SentenceTransformer(embedding_model)
        self.dimention = self.embedding_model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dimention)
        self.reranker = CrossEncoder(rerank_model)
        
        self.texts: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []
    
    def _encode(self, texts: List[str]) -> np.ndarray:
        vectors = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        
        norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
        vectors = vectors / norms
        
        return vectors
    
    def add_documents(self, docs: List[DocumentChunk]) -> int:
        if not docs:
            return 0
        
        new_texts = [d.text for d in docs]
        new_metadatas = [d.metadata for d in docs]
        vectors = self._encode(new_texts)
        
        self.index.add(vectors)
        self.texts.extend(new_texts)
        self.metadatas.extend(new_metadatas)
    
    def search(self, query: str, recall_k: int = 5, rerank_k: int = 3) -> List[Dict[str, Any]]:
        if not self.index or not self.texts:
            return []
        
        query_vec = self._encode([query])
        recall_k = min(recall_k, len(self.texts))
        scores, indices = self.index.search(query_vec, recall_k)
        
        idxs = indices[0].tolist()
        scs = scores[0].tolist()
        
        candidates: List[Dict[str, Any]] = []
        for i, idx in enumerate(idxs):
            if idx < 0 or idx >= len(self.texts):
                continue
            candidates.append(
                {
                    "text": self.texts[idx],
                    "metadata": self.metadatas[idx],
                    "score": float(scs[i]),
                }
            )
        
        if not candidates:
            return []
        
        pairs = [[query, c["text"]] for c in candidates]
        
        rerank_scores = self.reranker.predict(pairs)
        for c, s in zip(candidates, rerank_scores):
            c["rerank_score"] = float(s)
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        
        rerank_k = min(rerank_k, len(candidates))
        results = candidates[:rerank_k]
        
        return results