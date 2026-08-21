"""电商客服工具：检索知识库（RAG）。"""

from .base import Tool
from .registry import register
from ..rag.retriever import retrieve


@register
class RagSearchTool(Tool):
    name = "rag_search"
    description = "检索退换货政策、配送说明、FAQ 等知识库，回答知识型问题"
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "要检索的问题，如：退货政策是什么"},
        },
        "required": ["query"],
    }

    def execute(self, query: str) -> str:
        return retrieve(query)
