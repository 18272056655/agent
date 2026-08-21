"""检索后端：keyword（2-gram）与 vector（BGE 语义）。"""

from .keyword_backend import score_chunk
from .vector_backend import cosine_similarity

__all__ = ["score_chunk", "cosine_similarity"]
