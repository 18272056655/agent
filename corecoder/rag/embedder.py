"""文本向量化（M2.2）：硅基流动 BGE 模型，OpenAI 兼容接口。

client 懒加载：通过 Config 读取 SILICONFLOW_API_KEY / SILICONFLOW_BASE_URL，
未配置 key 时 import 不报错，调用 embed 才给出清晰错误。
"""

from openai import OpenAI

from ..config import Config

_MODEL = "BAAI/bge-m3"
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        cfg = Config.from_env()
        if not cfg.siliconflow_api_key:
            raise RuntimeError(
                "缺少 SILICONFLOW_API_KEY：请在 .env 中配置后重试"
                "（M2.2 向量检索需要）"
            )
        _client = OpenAI(
            api_key=cfg.siliconflow_api_key,
            base_url=cfg.siliconflow_base_url or "https://api.siliconflow.cn/v1",
        )
    return _client


def embed(text: str) -> list[float]:
    """把单段文本转成 1024 维向量。"""
    resp = _get_client().embeddings.create(model=_MODEL, input=text)
    return resp.data[0].embedding


def reset_client() -> None:
    """清空缓存的 client（配置变更 / 测试用）。"""
    global _client
    _client = None
