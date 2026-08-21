"""Tool registry — 装饰器注册表（M7）。

工具类各自通过 @register 装饰器自注册进 registry；本文件只负责导入
触发注册，并以「名字」声明分组（职责与顺序），实例化与「读留写裁」
裁剪由 registry.build_tools 机械化完成。

新增工具：写工具类 + @register 即可，静态实例列表已废弃。
"""

from . import base  # noqa: F401  （确保 Tool 基类就绪）

# 触发 @register 注册（import 副作用）
from . import bash, read, write, edit, glob_tool, grep, agent, now  # noqa: F401
from . import (  # noqa: F401
    query_order,
    track_logistics,
    apply_refund,
    search_product,
    rag_search,
    memory_lookup,
    save_memory,
    create_ticket,
)

# 注册表 API
from .registry import (  # noqa: F401
    register,
    get_tool,
    get_tool_class,
    build_tool,
    build_tools,
    iter_tool_classes,
    all_tool_names,
)

# 分组仍按名字声明；实例化与裁剪交给注册表
CODING_TOOL_NAMES = [
    "bash", "read_file", "write_file", "edit_file",
    "glob", "grep", "agent", "now",
]
ECOM_TOOL_NAMES = [
    "query_order", "track_logistics", "apply_refund",
    "search_product", "rag_search",
    "memory_lookup", "save_memory", "create_ticket",
]

# CoreCoder 原有的 coding 工具集
ALL_CODING_TOOLS = build_tools(CODING_TOOL_NAMES)

# 电商客服工具集：Agent() 默认使用的工具
ALL_TOOLS = build_tools(ECOM_TOOL_NAMES)
