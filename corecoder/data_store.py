"""电商数据加载层（M1 数据层 + M6.1 DataProvider 抽象）。

统一从这里读取订单 / 商品 / 物流数据。数据源被抽象成 DataProvider 接口：

- JsonDataProvider（默认）：读 `data/*.json`，带进程级缓存
- HttpDataProvider（占位）：未来接真实订单/商品 API，用 DATA_HTTP_BASE_URL
  指向服务端；未配置 base_url 时抛 NotImplementedError，绝不静默返回假数据

后端由环境变量 DATA_BACKEND 切换（json 默认 / http）。

工具仍通过 load_json / load_orders / load_products / load_logistics 函数式接口
取数，底层后端整体替换时工具零改动。
"""

import json
import os
from abc import ABC, abstractmethod
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
HTTP_BASE_URL = os.getenv("DATA_HTTP_BASE_URL", "").rstrip("/")


class DataProvider(ABC):
    """数据源抽象：订单 / 商品 / 物流。实现可读本地 JSON 或远端 HTTP。"""

    @abstractmethod
    def load_json(self, filename: str) -> object:
        """加载指定文件名（如 orders.json）对应的数据。"""

    def load_orders(self) -> dict:
        """按 order_id 索引的订单字典。"""
        return self.load_json("orders.json")

    def load_products(self) -> list:
        """商品列表。"""
        return self.load_json("products.json")

    def load_logistics(self) -> dict:
        """按 tracking_no 索引的物流字典。"""
        return self.load_json("logistics.json")


class JsonDataProvider(DataProvider):
    """默认实现：读 data/*.json，带进程级缓存。"""

    def __init__(self, data_dir: Path | None = None):
        self.dir = data_dir or DATA_DIR
        self._cache: dict[str, object] = {}

    def load_json(self, filename: str) -> object:
        if filename not in self._cache:
            path = self.dir / filename
            self._cache[filename] = json.loads(path.read_text(encoding="utf-8"))
        return self._cache[filename]


class HttpDataProvider(DataProvider):
    """占位实现：未来接真实订单/商品 API。

    用 DATA_HTTP_BASE_URL（或构造参数 base_url）指向服务端，
    load_json 请求 {base}/{filename} 并解析 JSON 响应；
    未配置 base_url 时抛 NotImplementedError，避免静默返回假数据。
    """

    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or HTTP_BASE_URL).rstrip("/")

    def load_json(self, filename: str) -> object:
        if not self.base_url:
            raise NotImplementedError(
                "HttpDataProvider 尚未接入真实服务：请先设置 DATA_HTTP_BASE_URL，"
                "或保持 DATA_BACKEND=json 使用本地数据"
            )
        import urllib.request

        url = f"{self.base_url}/{filename}"
        with urllib.request.urlopen(url, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))


_PROVIDER: DataProvider | None = None


def get_provider() -> DataProvider:
    """按 DATA_BACKEND 环境开关返回全局 provider（懒加载单例）。"""
    global _PROVIDER
    if _PROVIDER is None:
        backend = os.getenv("DATA_BACKEND", "json").strip().lower()
        _PROVIDER = HttpDataProvider() if backend == "http" else JsonDataProvider()
    return _PROVIDER


def reset_provider() -> None:
    """清空 provider 单例（测试用，配合 monkeypatch 环境变量）。"""
    global _PROVIDER
    _PROVIDER = None


# ---------------------------------------------------------------------------
# 兼容层：工具继续用函数式接口，底层后端可整体替换
# ---------------------------------------------------------------------------
def load_json(filename: str) -> object:
    return get_provider().load_json(filename)


def load_orders() -> dict:
    """按 order_id 索引的订单字典。"""
    return get_provider().load_orders()


def load_products() -> list:
    """商品列表。"""
    return get_provider().load_products()


def load_logistics() -> dict:
    """按 tracking_no 索引的物流字典。"""
    return get_provider().load_logistics()
