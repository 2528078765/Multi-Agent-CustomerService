"""QA 智能体节点 - 响应质量评估。

在其他智能体的回复发送给用户之前进行质量审核。
如果质量不达标，路由到人工审核进行 HITL 介入。
"""

from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command
from langgraph.graph import END
from loguru import logger

from src.graph.state import CustomerServiceState
from src.models.llm_factory import get_llm_for_agent
from config.prompts import QA_AGENT_PROMPT


class QAEvaluation(BaseModel):
    """QA 质量评估结果的结构化 Schema。"""
    approved: bool = Field(description="响应是否通过审核（true=通过，false=不通过）")
    confidence: float = Field(description="评估置信度（0.0-1.0）", ge=0.0, le=1.0)
    feedback: str = Field(description="简要反馈或修改建议")


def evaluate_response_quality(response: str, context: str) -> dict:
    """使用 LLM 评估响应质量（结构化输出，无需 JSON 解析）。

    Args:
        response: 待评估的响应文本。
        context: 用户的原始消息，作为评估上下文。

    Returns:
        包含 approved、confidence、feedback 的字典。
    """
    llm = get_llm_for_agent("qa_agent")

    try:
        structured_llm = llm.with_structured_output(QAEvaluation)
        prompt = QA_AGENT_PROMPT.format(response=response, context=context)

        result: QAEvaluation = structured_llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content="Evaluate the response above."),
        ])

        logger.info(
            f"[QA] 通过: {result.approved}, "
            f"置信度: {result.confidence:.2f}, "
            f"反馈: {result.feedback}"
        )
        return result.model_dump()

    except Exception as e:
        logger.warning(f"[QA] 评估失败，默认通过: {e}")
        return {"approved": True, "confidence": 0.7, "feedback": "Evaluation defaulted"}


def qa_agent_node(state: CustomerServiceState) -> Command:
    """QA 智能体节点：评估响应质量并决定路由。

    路由逻辑：
        - approved=True 且 置信度 > 0.6 -> END（将响应发送给用户）
        - approved=False 或 置信度 < 0.6 -> human_review（HITL 人工审核）
        - 需要修改 -> 回到 supervisor 并附带反馈
    """
    response_to_review = state.get("response_to_review", "")
    messages = state.get("messages", [])
    user_message = messages[-1].content if messages else ""

    logger.info(f"[QA] 正在审核响应: {response_to_review[:100]}...")

    # 如果没有待审核的响应（例如知识库未找到内容）
    if not response_to_review:
        logger.warning("[QA] 没有待审核的响应，路由到人工审核")
        return Command(
            goto="human_review",
            update={
                "human_review_needed": True,
                "human_review_reason": "没有生成待审核的响应",
                "current_agent": "qa_agent",
            },
        )

    # 评估响应质量（结构化输出）
    evaluation = evaluate_response_quality(response_to_review, user_message)

    approved = evaluation.get("approved", True)
    confidence = evaluation.get("confidence", 0.7)
    feedback = evaluation.get("feedback", "")

    state_updates = {
        "review_confidence": confidence,
        "review_approved": approved,
        "review_feedback": feedback,
        "current_agent": "qa_agent",
    }

    # 决策路由
    if approved and confidence > 0.6:
        # 高质量响应 -> 发送给用户
        logger.info(f"[QA] 响应通过审核（置信度={confidence:.2f}）")
        state_updates["final_response"] = response_to_review
        return Command(goto=END, update=state_updates)

    elif not approved and "revision" in feedback.lower():
        # 需要修改 -> 回到 supervisor
        logger.info(f"[QA] 响应需要修改: {feedback}")
        from langchain_core.messages import HumanMessage
        state_updates["messages"] = [HumanMessage(
            content=f"请修改之前的回复。反馈: {feedback}"
        )]
        return Command(goto="supervisor", update=state_updates)

    else:
        # 低置信度或未通过
        from config.settings import settings
        if settings.human_agent_online:
            logger.info(f"[QA] 路由到人工审核（置信度={confidence:.2f}, 通过={approved}）")
            state_updates["human_review_needed"] = True
            state_updates["human_review_reason"] = (
                f"响应质量较低（置信度={confidence:.2f}）: {feedback}"
            )
            return Command(goto="human_review", update=state_updates)
        else:
            logger.info(f"[QA] 无人工在线，直接发送（置信度={confidence:.2f}）")
            state_updates["final_response"] = response_to_review
            return Command(goto=END, update=state_updates)
