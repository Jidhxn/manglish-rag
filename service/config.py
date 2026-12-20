import os
from pydantic import BaseModel


class Settings(BaseModel):
    assets_dir: str = 'assets'
    model: str = ''                  # empty: use the model named in assets/meta.json
    device: str = 'cpu'
    transform: str = 'lex'           # Manglish fix: 'lex' = word tables (DUK, then lexicon); 'gemini' = Gemini rewrite,
                                     # falling back to 'lex' without a key or on any error; 'none' = off
    use_bm25: bool = True            # hybrid: dense + character 4-gram BM25, fused with RRF
    reranker: str = ''               # e.g. BAAI/bge-reranker-v2-m3; empty = no reranking
    rerank_depth: int = 20
    gemini_model: str = 'gemini-3.5-flash-lite'

    @classmethod
    def from_env(cls) -> 'Settings':
        env = {k: os.environ['MRAG_' + k.upper()] for k in cls.model_fields if 'MRAG_' + k.upper() in os.environ}
        return cls(**env)