"""Base class for all tools."""

from abc import ABC, abstractmethod


class Tool(ABC):
    """Minimal tool interface. Subclass this to add new capabilities.

    access: read/write 元数据标签（M7）——
        "read"  = 只读查询、无副作用；
        "write" = 会变更状态或落盘。
    persona 构建按此机械化裁剪：只读角色声明 access=("read",) 时，
    write 类工具即使被误列也会被自动裁掉（读留写裁）。
    """

    name: str
    description: str
    parameters: dict  # JSON Schema for the function args
    access: str = "read"

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """Run the tool and return a text result."""
        ...

    def schema(self) -> dict:
        """OpenAI function-calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
