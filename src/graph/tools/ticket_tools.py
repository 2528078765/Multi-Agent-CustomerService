"""客服系统的工单处理工具。

这些工具使用模拟数据来模拟订单/工单管理后端。
在生产环境中，这些工具会连接真实的数据库 API。
"""

import uuid
from typing import Optional, Dict, Any
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from loguru import logger


# ============================================================
# 输入 Schema（用于工具参数校验的 Pydantic 模型）
# ============================================================

class OrderQueryInput(BaseModel):
    """订单查询的输入 Schema。"""
    order_id: str = Field(description="订单号，例如 ORD-2024-001")
    user_id: str = Field(description="用户 ID，用于权限验证")


class RefundRequestInput(BaseModel):
    """退款申请的输入 Schema。"""
    order_id: str = Field(description="需要退款的订单号")
    reason: str = Field(description="退款原因")
    amount: Optional[float] = Field(
        default=None, description="退款金额（可选，默认全额退款）"
    )


class CreateTicketInput(BaseModel):
    """创建工单的输入 Schema。"""
    ticket_type: str = Field(
        description="工单类型：refund（退款）、exchange（换货）、repair（维修）、consultation（咨询）"
    )
    description: str = Field(description="问题的详细描述")
    priority: Optional[str] = Field(
        default="medium", description="优先级：low（低）、medium（中）、high（高）、urgent（紧急）"
    )


# ============================================================
# 模拟数据库（模拟后端订单/工单系统）
# ============================================================

MOCK_ORDERS: Dict[str, Dict[str, Any]] = {
    "ORD-2024-001": {
        "order_id": "ORD-2024-001",
        "user_id": "user_001",
        "status": "delivered",
        "items": [{"name": "Wireless Headphones", "price": 299.00, "quantity": 1}],
        "total": 299.00,
        "created_at": "2024-01-15T10:30:00Z",
    },
    "ORD-2024-002": {
        "order_id": "ORD-2024-002",
        "user_id": "user_001",
        "status": "shipped",
        "items": [{"name": "Smart Watch", "price": 599.00, "quantity": 1}],
        "total": 599.00,
        "created_at": "2024-01-20T14:20:00Z",
    },
    "ORD-2024-003": {
        "order_id": "ORD-2024-003",
        "user_id": "user_002",
        "status": "processing",
        "items": [{"name": "Bluetooth Speaker", "price": 159.00, "quantity": 2}],
        "total": 318.00,
        "created_at": "2024-01-25T09:00:00Z",
    },
}

MOCK_REFUNDS: Dict[str, Dict[str, Any]] = {}
MOCK_TICKETS: Dict[str, Dict[str, Any]] = {}


# ============================================================
# 工具实现
# ============================================================

@tool(args_schema=OrderQueryInput)
def query_order(order_id: str, user_id: str) -> Dict[str, Any]:
    """根据订单号查询订单详情。会验证用户权限。

    Args:
        order_id: 要查询的订单号（例如 ORD-2024-001）
        user_id: 用户 ID，用于权限验证

    Returns:
        订单详情，包括状态、商品和总金额。
    """
    logger.info(f"[Tool] query_order: order_id={order_id}, user_id={user_id}")

    order = MOCK_ORDERS.get(order_id)
    if not order:
        return {"success": False, "error": f"Order {order_id} does not exist"}

    if order["user_id"] != user_id:
        return {"success": False, "error": "Permission denied: order belongs to another user"}

    return {"success": True, "order": order}


@tool(args_schema=RefundRequestInput)
def request_refund(order_id: str, reason: str, amount: Optional[float] = None) -> Dict[str, Any]:
    """为订单提交退款申请。只有已发货或已签收的订单可以退款。

    Args:
        order_id: 需要退款的订单号
        reason: 退款原因
        amount: 可选退款金额。未指定时默认全额退款。

    Returns:
        退款申请确认信息，包含退款 ID。
    """
    logger.info(f"[Tool] request_refund: order_id={order_id}, reason={reason}, amount={amount}")

    order = MOCK_ORDERS.get(order_id)
    if not order:
        return {"success": False, "error": f"Order {order_id} does not exist"}

    if order["status"] not in ["delivered", "shipped"]:
        return {
            "success": False,
            "error": f"Cannot refund order with status '{order['status']}'. Only delivered or shipped orders can be refunded.",
        }

    refund_amount = amount if amount is not None else order["total"]
    refund_id = f"RF-{str(uuid.uuid4())[:8].upper()}"

    MOCK_REFUNDS[refund_id] = {
        "refund_id": refund_id,
        "order_id": order_id,
        "amount": refund_amount,
        "reason": reason,
        "status": "pending",
        "created_at": "2024-01-25T09:00:00Z",
    }

    return {
        "success": True,
        "refund_id": refund_id,
        "amount": refund_amount,
        "message": f"Refund request submitted. Refund ID: {refund_id}. Expected processing time: 3-5 business days.",
    }


@tool
def check_refund_status(refund_id: str) -> Dict[str, Any]:
    """查询退款申请的状态。

    Args:
        refund_id: 要查询的退款 ID（例如 RF-XXXXXXXX）

    Returns:
        退款状态信息。
    """
    logger.info(f"[Tool] check_refund_status: refund_id={refund_id}")

    refund = MOCK_REFUNDS.get(refund_id)
    if not refund:
        return {"success": False, "error": f"Refund {refund_id} not found"}

    return {"success": True, "refund": refund}


@tool(args_schema=CreateTicketInput)
def create_ticket(ticket_type: str, description: str, priority: str = "medium") -> Dict[str, Any]:
    """为无法自动解决的问题创建客服工单。

    Args:
        ticket_type: 工单类型 - refund（退款）、exchange（换货）、repair（维修）、consultation（咨询）
        description: 问题的详细描述
        priority: 优先级 - low（低）、medium（中）、high（高）、urgent（紧急）

    Returns:
        工单创建确认信息，包含工单 ID。
    """
    logger.info(f"[Tool] create_ticket: type={ticket_type}, priority={priority}")

    valid_types = ["refund", "exchange", "repair", "consultation"]
    if ticket_type not in valid_types:
        return {
            "success": False,
            "error": f"Invalid ticket type. Valid types: {', '.join(valid_types)}",
        }

    valid_priorities = ["low", "medium", "high", "urgent"]
    if priority not in valid_priorities:
        priority = "medium"

    ticket_id = f"TK-{str(uuid.uuid4())[:8].upper()}"
    ticket = {
        "ticket_id": ticket_id,
        "type": ticket_type,
        "description": description,
        "priority": priority,
        "status": "open",
    }

    MOCK_TICKETS[ticket_id] = ticket

    return {
        "success": True,
        "ticket": ticket,
        "message": f"Ticket {ticket_id} created. We will process it as soon as possible.",
    }


# 导出工具列表，供智能体绑定使用
ticket_tools = [query_order, request_refund, check_refund_status, create_ticket]
