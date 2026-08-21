"""装饰器驱动的工具注册表（M7：替代 tools/__init__.py 手写静态实例列表）。

每个工具模块用 @register 装饰器把工具类自注册进 _REGISTRY；实例化与
「读留写裁」裁剪由这里机械化完成：

    - build_tools(names, access)  按名字实例化；access 限定访问级别后，
      级别不符的工具被自动裁掉（读留写裁）
    - get_tool(name)              带单例缓存，行为与旧版静态列表查询一致
    - build_tool(name, **kwargs)  每次新建实例，供注入 MemoryStore/TicketStore 等

新增工具只需：写工具类 + 顶部 @register，无需再改任何静态列表。
"""

from .base import Tool

ACCESS_READ = "read"
ACCESS_WRITE = "write"

_REGISTRY: dict[str, type[Tool]] = {}
_INSTANCES: dict[str, Tool] = {}


def register(cls: type[Tool]) -> type[Tool]:
    """类装饰器：把工具类注册进注册表。name 必须已定义且唯一（同名不同类报错）。"""
    name = getattr(cls, "name", None)
    if not name:
        raise ValueError(f"tool class {cls.__name__} must define .name before @register")
    if name in _REGISTRY and _REGISTRY[name] is not cls:
        raise ValueError(f"duplicate tool registration: {name}")
    _REGISTRY[name] = cls
    return cls


def get_tool_class(name: str) -> type[Tool] | None:
    """按名字查工具类；未注册返回 None。"""
    return _REGISTRY.get(name)


def iter_tool_classes():
    """遍历所有已注册的工具类（供元数据检查/批量构建）。"""
    return iter(_REGISTRY.values())


def all_tool_names() -> list[str]:
    """返回所有已注册的工具名。"""
    return list(_REGISTRY)


def build_tool(name: str, **kwargs) -> Tool:
    """实例化一个工具（每次新建，供注入 store 等场景）。"""
    cls = _REGISTRY.get(name)
    if cls is None:
        raise KeyError(f"unknown tool: {name} (registered: {sorted(_REGISTRY)})")
    return cls(**kwargs)


def build_tools(names, access=None) -> list[Tool]:
    """按名字列表实例化；access 限定访问级别（如 ("read",)），不符的工具机械化裁掉。

    access=None 表示不过滤（保留全部）。
    """
    tools = []
    for name in names:
        cls = _REGISTRY.get(name)
        if cls is None:
            raise KeyError(f"unknown tool: {name} (registered: {sorted(_REGISTRY)})")
        if access is not None and getattr(cls, "access", ACCESS_READ) not in access:
            continue  # 读留写裁：该角色不允许此访问级别
        tools.append(cls())
    return tools


def get_tool(name: str, **kwargs) -> Tool | None:
    """查询工具（带单例缓存，行为与旧版静态列表一致）；未知名字返回 None。"""
    if name not in _INSTANCES:
        cls = _REGISTRY.get(name)
        if cls is None:
            return None
        _INSTANCES[name] = cls(**kwargs)
    return _INSTANCES[name]
