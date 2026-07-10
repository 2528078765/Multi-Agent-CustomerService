"""FastAPI 聊天路由 - 客服系统的 REST API。"""

import uuid
from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from loguru import logger

from src.graph.graph import create_customer_service_graph
from langchain_core.messages import HumanMessage
from langgraph.types import Command

router = APIRouter(prefix="/api", tags=["customer-service"])

# 图单例
_app_graph = None


def get_graph():
    """获取或创建图单例。"""
    global _app_graph
    if _app_graph is None:
        _app_graph = create_customer_service_graph()
    return _app_graph


# ============================================================
# 请求/响应 Schema
# ============================================================

class ChatRequest(BaseModel):
    """聊天请求 Schema。"""
    message: str = Field(..., description="用户消息")
    user_id: str = Field(default="user_001", description="用户 ID")
    session_id: Optional[str] = Field(default=None, description="会话 ID，用于保持对话连续性")
    model_provider: Optional[str] = Field(default=None, description="模型提供商: openai, qwen, zhipu, wenxin")


class ChatResponse(BaseModel):
    """聊天响应 Schema。"""
    response: str = Field(..., description="智能体回复")
    session_id: str = Field(..., description="会话 ID")
    intent: Optional[str] = Field(default=None, description="检测到的意图")
    confidence: Optional[float] = Field(default=None, description="意图置信度")
    agent: Optional[str] = Field(default=None, description="处理请求的智能体")
    ticket_id: Optional[str] = Field(default=None, description="工单 ID（如已创建）")
    human_review_required: bool = Field(default=False, description="是否需要人工审核")


class HumanReviewRequest(BaseModel):
    """人工审核决策 Schema。"""
    session_id: str = Field(..., description="会话 ID")
    action: str = Field(..., description="approve（批准）、revise（修改）或 respond_directly（直接回复）")
    feedback: Optional[str] = Field(default=None, description="修改反馈（用于 'revise' 操作）")
    response: Optional[str] = Field(default=None, description="直接回复内容（用于 'respond_directly' 操作）")


# ============================================================
# API 端点
# ============================================================

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """通过多智能体系统处理用户消息。

    此端点将消息路由通过 Supervisor -> 专家智能体 -> QA 的流水线。
    如果触发了人工审核，响应中会标明。
    """
    logger.info(f"[API] 收到用户 {request.user_id} 的消息: {request.message[:100]}")

    app = get_graph()
    session_id = request.session_id or f"session_{str(uuid.uuid4())[:8]}"
    config = {"configurable": {"thread_id": session_id}}

    # 构建初始状态
    initial_state = {
        "messages": [HumanMessage(content=request.message)],
        "user_id": request.user_id,
        "session_id": session_id,
        "intent": None,
        "intent_confidence": 0.0,
        "current_agent": None,
        "search_query": None,
        "retrieved_docs": [],
        "knowledge_response": None,
        "action_type": None,
        "action_params": {},
        "ticket_id": None,
        "ticket_status": None,
        "response_to_review": None,
        "review_confidence": 0.0,
        "review_approved": False,
        "review_feedback": None,
        "human_review_needed": False,
        "human_review_reason": None,
        "human_decision": None,
        "final_response": None,
        "response_sources": [],
        "error": None,
        "model_provider": request.model_provider,
    }

    try:
        result = app.invoke(initial_state, config=config)

        # 检查是否暂停等待人工审核
        state_snapshot = app.get_state(config)
        if state_snapshot and state_snapshot.next and "human_review" in state_snapshot.next:
            return ChatResponse(
                response="[需要人工审核] 请通过 /api/human-review 审核并回复",
                session_id=session_id,
                intent=result.get("intent"),
                confidence=result.get("intent_confidence"),
                agent=result.get("current_agent"),
                ticket_id=result.get("ticket_id"),
                human_review_required=True,
            )

        return ChatResponse(
            response=result.get("final_response", "未生成回复。"),
            session_id=session_id,
            intent=result.get("intent"),
            confidence=result.get("intent_confidence"),
            agent=result.get("current_agent"),
            ticket_id=result.get("ticket_id"),
            human_review_required=False,
        )

    except Exception as e:
        logger.error(f"[API] 聊天错误: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/human-review", response_model=ChatResponse)
async def human_review(request: HumanReviewRequest):
    """提交人工审核决策以恢复暂停的对话。

    当 /api/chat 返回 human_review_required=True 时使用此端点。
    """
    logger.info(f"[API] 会话 {request.session_id} 的人工审核: action={request.action}")

    app = get_graph()
    config = {"configurable": {"thread_id": request.session_id}}

    decision = {"action": request.action}
    if request.feedback:
        decision["feedback"] = request.feedback
    if request.response:
        decision["response"] = request.response

    try:
        result = app.invoke(Command(resume=decision), config=config)

        return ChatResponse(
            response=result.get("final_response", "未生成回复。"),
            session_id=request.session_id,
            human_review_required=False,
        )

    except Exception as e:
        logger.error(f"[API] 人工审核错误: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health")
async def health():
    """健康检查端点。"""
    return {"status": "healthy", "service": "customer-service-agent"}
