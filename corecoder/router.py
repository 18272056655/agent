"""
=============================================================================
M4 意图路由 — 把用户输入按关键词分发给对应的子 Agent
=============================================================================

顺序是命门，不能乱调：
    1. 投诉词最先匹配 —— "我要投诉退款慢" 同时含「投诉」和「退款」，
       必须让投诉先命中，否则会被误判成售后。
    2. 记忆词次之 —— "帮我记一下 XX" 必须到售后（唯一同时有 save_memory
       和 memory_lookup 的角色）。若排在售前词后面，「帮我记一下…下次推荐…」
       会被"推荐"劫持到没有 save_memory 的售前，记忆在物理上永远无法完成。
    3. 售后词次之 —— 订单/物流/退款是售后高频域。
    4. 售前词最后 —— 推荐/购买咨询。

两条路径：
    快路径：任一关键词命中，直接返回，零成本（纯函数，可单测）。
    慢路径：全部未命中时，若传入 llm 则用一次 chat 做意图分类兜底
    （覆盖错别字 / 口语化表达，如「推贱一款手机」），分类失败回落默认售后；
    不传 llm 时行为与旧版完全一致（纯函数兜底默认售后）。
=============================================================================
"""

from .personas import DEFAULT_INTENT

# 每个意图的关键词表（命中任一即路由到该意图）
_COMPLAINT_KEYWORDS = ["投诉", "差评", "态度", "气死", "举报", "骗子"]
_MEMORY_KEYWORDS = ["记一下", "记住", "记下", "帮我记", "偏好"]
_AFTERSALE_KEYWORDS = ["订单", "物流", "发货", "退货", "退款", "签收"]
_SALES_KEYWORDS = ["推荐", "有没有", "多少钱", "买", "介绍"]

_CLASSIFY_SYSTEM = (
    "你是电商客服意图分类器。只输出一个词：sales、aftersale 或 complaint。\n"
    "- sales：购买咨询、商品推荐、价格库存\n"
    "- aftersale：订单、物流、退款、退换货、保存记忆\n"
    "- complaint：投诉、举报、差评、不满\n"
    "不要解释，不要标点，只输出那一个词。"
)


def route(text: str, llm=None) -> str:
    """根据关键词把用户输入路由到一个意图名（sales / aftersale / complaint）。

    快路径：关键词命中（顺序不可调整：投诉词必须排最前，否则
    「我要投诉退款慢」会被误判成售后）直接返回，不做任何 LLM 调用。
    慢路径：全部未命中且提供 llm 时，用一次 chat 做意图分类兜底，
    覆盖错别字 / 口语化表达；llm 缺失或分类失败时回落默认售后。
    """
    if any(k in text for k in _COMPLAINT_KEYWORDS):
        return "complaint"          # 投诉优先匹配
    if any(k in text for k in _MEMORY_KEYWORDS):
        return "aftersale"          # 记忆优先于售前：防「帮我记…下次推荐…」被"推荐"劫持
    if any(k in text for k in _AFTERSALE_KEYWORDS):
        return "aftersale"
    if any(k in text for k in _SALES_KEYWORDS):
        return "sales"
    if llm is not None:
        return _classify_with_llm(text, llm)
    return DEFAULT_INTENT           # 默认售后


def _classify_with_llm(text: str, llm) -> str:
    """LLM 兜底分类：一次 chat 调用，从输出里挑三选一，失败回落默认。

    对 llm 的任何异常（网络、预算超限、格式异常）都吞掉并回落默认，
    保证路由永不崩溃——慢路径只是「锦上添花」，不应影响主链路。
    """
    try:
        resp = llm.chat(
            [
                {"role": "system", "content": _CLASSIFY_SYSTEM},
                {"role": "user", "content": text},
            ]
        )
        label = (resp.content or "").strip().lower()
    except Exception:
        return DEFAULT_INTENT
    if "sales" in label:
        return "sales"
    if "complaint" in label:
        return "complaint"
    if "aftersale" in label or "after" in label:
        return "aftersale"
    return DEFAULT_INTENT
