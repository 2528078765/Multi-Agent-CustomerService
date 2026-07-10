"""Supervisor 节点 - 意图分析与条件路由。

Supervisor 是中央协调器，负责分析用户消息、判断意图，
并使用 LangGraph 的 Command API 路由到对应的专家智能体。
支持"人工客服接管"模式：一旦用户要求转人工，后续所有消息都由小慧处理。
"""

from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command
from langgraph.graph import END
from loguru import logger

from src.graph.state import CustomerServiceState
from src.models.llm_factory import get_llm_for_agent
from config.prompts import SUPERVISOR_PROMPT


class IntentAnalysis(BaseModel):
    """意图分析的结构化输出 Schema。"""
    intent: Literal["transfer_to_human", "complaint", "qa", "ticket", "unknown"] = Field(
        description="用户意图类别"
    )
    confidence: float = Field(description="置信度（0.0-1.0）", ge=0.0, le=1.0)
    reason: str = Field(description="判断依据的简要说明")


def analyze_intent(message: str) -> dict:
    """使用 LLM 分析用户意图和置信度（结构化输出）。

    Args:
        message: 用户的消息文本。

    Returns:
        包含 intent、confidence、reason 的字典。
    """
    llm = get_llm_for_agent("supervisor")

    try:
        structured_llm = llm.with_structured_output(IntentAnalysis)
        result: IntentAnalysis = structured_llm.invoke([
            SystemMessage(content=SUPERVISOR_PROMPT),
            HumanMessage(content=message),
        ])

        logger.info(
            f"[Supervisor] Intent: {result.intent}, "
            f"Confidence: {result.confidence}, "
            f"Reason: {result.reason}"
        )
        return result.model_dump()

    except Exception as e:
        logger.warning(f"[Supervisor] 意图分析失败: {e}")
        return {"intent": "unknown", "confidence": 0.0, "reason": str(e)}


def supervisor_node(state: CustomerServiceState) -> Command:
    """Supervisor 节点：分析用户意图并路由到专家智能体。

    这是每条用户消息的入口节点。它使用 Command API
    在一次返回中同时更新状态并路由到下一个节点。

    路由逻辑（优先级从高到低）：
        1. 当前已在 human_agent 模式 → 直接路由到小慧（人工客服）
        2. 用户明确要求转人工（transfer_to_human）→ 路由到小慧，切换模式
        3. 投诉（complaint）→ 路由到小慧，切换模式
        4. qa + 置信度 > 0.7 → knowledge_base（知识库问答）
        5. ticket + 置信度 > 0.7 → ticket_agent（工单处理）
        6. 置信度 < 0.5 → 反问"是否需要转人工客服？"
        7. 默认 → knowledge_base（知识库问答）
    """
    # 获取最新的用户消息
    messages = state.get("messages", [])
    user_message = messages[-1].content if messages else ""

    logger.info(f"[Supervisor] 正在分析消息: {user_message[:100]}...")

    # ============================================================
    # 优先级 1：已在人工客服模式 → 直接路由到小慧
    # ============================================================
    conversation_mode = state.get("conversation_mode", "ai")
    if conversation_mode == "human_agent":
        logger.info("[Supervisor] 当前为人工客服模式，路由到 human_review（小慧）")
        return Command(
            goto="human_review",
            update={
                "current_agent": "supervisor",
                "human_review_reason": "人工客服模式（小慧接管中）",
                "human_review_needed": True,
            },
        )

    # 使用 LLM 分析意图
    intent_result = analyze_intent(user_message)

    intent = intent_result.get("intent", "unknown")
    confidence = intent_result.get("confidence", 0.0)
    reason = intent_result.get("reason", "")

    # 更新状态中的意图分析结果
    state_updates = {
        "intent": intent,
        "intent_confidence": confidence,
        "current_agent": "supervisor",
    }

    # ============================================================
    # 优先级 2：用户要求转人工 / 投诉 → 路由到人工审核
    # 具体选择（真人 or 小慧）由 human_review 节点处理
    # ============================================================
    if (intent == "transfer_to_human" and confidence > 0.7) or intent == "complaint":
        trigger_type = "投诉" if intent == "complaint" else "转人工"
        logger.info(f"[Supervisor] {trigger_type}检测，路由到 human_review")
        state_updates["human_review_reason"] = f"检测到{trigger_type}: {reason}"
        state_updates["human_review_needed"] = True
        # 注意：不在此设置 conversation_mode，让 human_review 根据用户选择来设置
        return Command(goto="human_review", update=state_updates)

    # ============================================================
    # 优先级 4：高置信度问答 → 知识库
    # ============================================================
    if intent == "qa" and confidence > 0.7:
        logger.info("[Supervisor] 路由到 knowledge_base（问答意图）")
        state_updates["current_agent"] = "knowledge_base"
        state_updates["search_query"] = user_message
        return Command(goto="knowledge_base", update=state_updates)

    # ============================================================
    # 优先级 5：高置信度工单 → 工单智能体
    # ============================================================
    if intent == "ticket" and confidence > 0.7:
        logger.info("[Supervisor] 路由到 ticket_agent（工单意图）")
        state_updates["current_agent"] = "ticket_agent"
        return Command(goto="ticket_agent", update=state_updates)

    # ============================================================
    # 优先级 6：低置信度 → 反问是否需要人工客服
    # ============================================================
    if confidence < 0.5:
        logger.info("[Supervisor] 置信度低，询问用户是否需要人工客服")
        clarification = (
            "我不太确定您的需求，需要我帮您转接人工客服吗？\n\n"
            "您也可以直接告诉我：\n"
            "1. 咨询产品、配送、退货等问题（问答）\n"
            "2. 查询订单、申请退款、创建工单（操作）\n"
            "3. 回复\"转人工\"由人工客服为您服务"
        )
        state_updates["final_response"] = clarification
        return Command(goto=END, update=state_updates)

    # ============================================================
    # 优先级 7：默认 → 知识库
    # ============================================================
    logger.info("[Supervisor] 默认路由到 knowledge_base")
    state_updates["current_agent"] = "knowledge_base"
    state_updates["search_query"] = user_message
    return Command(goto="knowledge_base", update=state_updates)
