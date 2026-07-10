"""工单工具测试 - 无需 LLM 即可验证工具功能。"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from src.graph.tools.ticket_tools import (
    query_order,
    request_refund,
    check_refund_status,
    create_ticket,
    MOCK_ORDERS,
)


class TestQueryOrder:
    """query_order 工具的测试。"""

    def test_query_existing_order(self):
        """应返回有效订单的详情。"""
        result = query_order.invoke({
            "order_id": "ORD-2024-001",
            "user_id": "user_001",
        })
        assert result["success"] is True
        assert result["order"]["order_id"] == "ORD-2024-001"
        assert result["order"]["status"] == "delivered"

    def test_query_nonexistent_order(self):
        """对于不存在的订单应返回错误。"""
        result = query_order.invoke({
            "order_id": "ORD-999",
            "user_id": "user_001",
        })
        assert result["success"] is False
        assert "does not exist" in result["error"]

    def test_query_order_wrong_user(self):
        """当 user_id 不匹配时应拒绝访问。"""
        result = query_order.invoke({
            "order_id": "ORD-2024-001",
            "user_id": "user_999",
        })
        assert result["success"] is False
        assert "Permission denied" in result["error"]


class TestRequestRefund:
    """request_refund 工具的测试。"""

    def test_refund_delivered_order(self):
        """应成功退款已签收的订单。"""
        result = request_refund.invoke({
            "order_id": "ORD-2024-001",
            "reason": "Product defective",
        })
        assert result["success"] is True
        assert "refund_id" in result
        assert result["amount"] == 299.00

    def test_refund_processing_order_fails(self):
        """退款处理中的订单应失败。"""
        result = request_refund.invoke({
            "order_id": "ORD-2024-003",
            "reason": "Changed mind",
        })
        assert result["success"] is False
        assert "Cannot refund" in result["error"]

    def test_refund_nonexistent_order(self):
        """对于不存在的订单应失败。"""
        result = request_refund.invoke({
            "order_id": "ORD-999",
            "reason": "Test",
        })
        assert result["success"] is False

    def test_refund_partial_amount(self):
        """应支持部分退款金额。"""
        result = request_refund.invoke({
            "order_id": "ORD-2024-001",
            "reason": "Partial refund",
            "amount": 100.00,
        })
        assert result["success"] is True
        assert result["amount"] == 100.00


class TestCreateTicket:
    """create_ticket 工具的测试。"""

    def test_create_valid_ticket(self):
        """应使用有效参数创建工单。"""
        result = create_ticket.invoke({
            "ticket_type": "repair",
            "description": "Screen broken",
            "priority": "high",
        })
        assert result["success"] is True
        assert "ticket_id" in result["ticket"]
        assert result["ticket"]["status"] == "open"

    def test_create_ticket_invalid_type(self):
        """应拒绝无效的工单类型。"""
        result = create_ticket.invoke({
            "ticket_type": "invalid",
            "description": "Test",
        })
        assert result["success"] is False
        assert "Invalid ticket type" in result["error"]

    def test_create_ticket_default_priority(self):
        """默认优先级应为 medium。"""
        result = create_ticket.invoke({
            "ticket_type": "consultation",
            "description": "Need help",
        })
        assert result["success"] is True
        assert result["ticket"]["priority"] == "medium"


class TestKnowledgeSearch:
    """知识库搜索工具的测试。"""

    def test_search_payment(self):
        """应找到支付相关的 FAQ。"""
        from src.graph.tools.knowledge_tools import search_knowledge_base
        results = search_knowledge_base.invoke({"query": "支付方式"})
        assert len(results) > 0
        assert "支付" in results[0]["content"]

    def test_search_shipping(self):
        """应找到配送相关的 FAQ。"""
        from src.graph.tools.knowledge_tools import search_knowledge_base
        results = search_knowledge_base.invoke({"query": "配送时间"})
        assert len(results) > 0
        assert "配送" in results[0]["content"]

    def test_search_no_results(self):
        """对于无关查询应返回空列表。"""
        from src.graph.tools.knowledge_tools import search_knowledge_base
        results = search_knowledge_base.invoke({"query": "天气预报"})
        assert len(results) == 0
