"""M6.1 DataProvider 抽象测试：JSON 后端 / HTTP 占位 / DATA_BACKEND 开关。

关键：HttpDataProvider 是占位实现，未配置 DATA_HTTP_BASE_URL 时必须显式失败
（NotImplementedError），绝不静默返回假数据 —— 这是数据层的第一诚实底线。
"""

import pytest

from corecoder.data_store import (
    HttpDataProvider,
    JsonDataProvider,
    get_provider,
    load_json,
    load_logistics,
    load_orders,
    load_products,
    reset_provider,
)


def test_json_provider_reads_real_data():
    """默认后端读得到真实 mock 数据（orders/products/logistics）。"""
    p = JsonDataProvider()
    orders = p.load_orders()
    assert isinstance(orders, dict) and "ORD20260815001" in orders
    assert isinstance(p.load_products(), list) and len(p.load_products()) >= 1
    assert isinstance(p.load_logistics(), dict)


def test_get_provider_default_is_json(monkeypatch):
    """不设 DATA_BACKEND 时默认走本地 JSON。"""
    monkeypatch.delenv("DATA_BACKEND", raising=False)
    reset_provider()
    try:
        assert isinstance(get_provider(), JsonDataProvider)
    finally:
        reset_provider()


def test_data_backend_http_placeholder_without_url(monkeypatch):
    """DATA_BACKEND=http 但未配 DATA_HTTP_BASE_URL：必须显式失败，不能静默编造数据。"""
    monkeypatch.setenv("DATA_BACKEND", "http")
    monkeypatch.delenv("DATA_HTTP_BASE_URL", raising=False)
    reset_provider()
    try:
        with pytest.raises(NotImplementedError):
            get_provider().load_json("orders.json")
    finally:
        reset_provider()


def test_http_provider_requires_base_url():
    """直接构造 HttpDataProvider 而未给 base_url 也一样拒绝。"""
    with pytest.raises(NotImplementedError):
        HttpDataProvider().load_json("orders.json")


def test_module_level_functions_delegate(monkeypatch):
    """兼容层：load_orders() 等函数式接口照常工作（工具零改动）。"""
    monkeypatch.delenv("DATA_BACKEND", raising=False)
    reset_provider()
    try:
        assert "ORD20260815001" in load_orders()
        assert isinstance(load_products(), list)
        assert isinstance(load_logistics(), dict)
        assert isinstance(load_json("orders.json"), dict)
    finally:
        reset_provider()


def test_json_provider_isolated_data_dir(tmp_path):
    """JsonDataProvider 可指向自定义目录（测试/沙箱注入）。"""
    import json

    (tmp_path / "orders.json").write_text(
        json.dumps({"FAKE001": {"id": "FAKE001"}}), encoding="utf-8"
    )
    p = JsonDataProvider(tmp_path)
    assert p.load_orders()["FAKE001"]["id"] == "FAKE001"
