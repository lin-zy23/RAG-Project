import os
from openai import OpenAI


class Config:
    LLM_MODEL = "Qwen3-30B-A3B-Instruct-2507"
    EVALUATION_MODEL = "DeepSeek-R1-0528"
    
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    BASE_URL = "https://llmapi.paratera.com"
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    SERPER_API_URL = "https://google.serper.dev/search"
    SERPER_API_KEY = os.getenv("SERPER_API_KEY")
    
    BASE_CORPUS_DIR = "data/base_corpus"
    UPLOAD_DIR = "data/uploads"
    
    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 200
    TOP_K_RECALL = 10
    TOP_K_RERANK = 3
    
    @staticmethod
    def get_openai_client():
        return OpenAI(
            base_url=Config.BASE_URL,
            api_key=Config.OPENAI_API_KEY,
        )


if not os.path.exists(Config.UPLOAD_DIR):
    os.makedirs(Config.UPLOAD_DIR)