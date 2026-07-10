"""人工客服节点 - 小慧（AI 模拟人工客服）。

具有完整的工具调用能力（查订单、退款、创建工单、查知识库），
使用 LangChain 的 bind_tools + agent loop 模式执行实际操作。

当 HUMAN_AGENT_ONLINE=true 时，暂停等待真人客服；
当 HUMAN_AGENT_ONLINE=false 时，由 AI 驱动的小慧使用工具自主处理。
"""

from typing import Dict, Any, Set
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langgraph.types import Command, interrupt
from langgraph.graph import END
from loguru import logger

from src.graph.state import CustomerServiceState
from src.graph.tools.ticket_tools import ticket_tools
from src.graph.tools.knowledge_tools import knowledge_tools
from src.models.llm_factory import get_llm_for_agent, create_llm
from config.prompts import HUMAN_AGENT_PROMPT
from config.settings import settings

# 小慧可以使用的所有工具
XIAOHUI_TOOLS = ticket_tools + knowledge_tools


def _extract_completed_actions(messages: list) -> Set[str]:
    """从对话消息中提取已完成的工具操作，防止重复执行。

    Args:
        messages: 完整的对话消息列表。

    Returns:
        已完成操作的描述集合（如 "退款的订单ORD-2024-001"）。
    """
    actions: Set[str] = set()
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        content = str(getattr(msg, "content", ""))
        if "refund_id" in content and '"success": true' in content.lower() or "'success': True" in content:
            # 尝试提取订单号
            for prev_msg in messages:
                prev_content = str(getattr(prev_msg, "content", ""))
                if "ORD-" in prev_content and "refund" in prev_content.lower():
                    import re
                    order_ids = re.findall(r'ORD-\d{4}-\d{3}', prev_content)
                    for oid in order_ids:
                        actions.add(f"已退款的订单{oid}")
        if "ticket_id" in content and ('"success": true' in content.lower() or "'success': True" in content):
            import re
            ticket_ids = re.findall(r'TK-[A-Z0-9]{8}', content)
            for tid in ticket_ids:
                actions.add(f"已创建工单{tid}")
    return actions


def _build_conversation_for_xiaohui(state: CustomerServiceState) -> list:
    """从小慧接管以来的完整对话中提取上下文。

    包含之前的对话消息和工具调用结果，让小慧记住
    自己做过什么，避免重复操作。

    Args:
        state: 当前图状态。

    Returns:
        LangChain 消息列表，可直接传给 LLM。
    """
    messages = state.get("messages", [])
    # 取最近 20 条消息（含工具调用结果），确保上下文充足
    recent = messages[-20:] if len(messages) > 20 else messages

    # 提取已完成的动作摘要
    completed = _extract_completed_actions(messages)
    completed_text = ""
    if completed:
        completed_text = "\n## ⚠️ 你已完成的操作（不要重复执行！）\n"
        for action in sorted(completed):
            completed_text += f"- {action}\n"
        completed_text += "\n"

    history_parts: list[str] = []
    for msg in recent:
        role = "用户" if getattr(msg, "type", "") == "human" else "客服"
        content = str(getattr(msg, "content", ""))[:300]
        if content and "[修改请求]" not in content:
            history_parts.append(f"【{role}】{content}")

    history = "\n".join(history_parts) if history_parts else "（新对话）"

    user_message = ""
    for msg in reversed(messages):
        if getattr(msg, "type", "") == "human":
            user_message = str(getattr(msg, "content", ""))
            break

    prompt = HUMAN_AGENT_PROMPT.format(
        user_message=user_message,
        review_reason=state.get("human_review_reason", "用户需要人工服务"),
        agent_response=state.get("response_to_review", "无"),
        history=history,
    )

    prompt += f"""
## 工具列表
- **query_order** — 查订单（参数: order_id）
- **request_refund** — 申请退款（参数: order_id, reason）
- **check_refund_status** — 查退款进度（参数: refund_id）
- **create_ticket** — 建工单（参数: ticket_type, description）
- **search_knowledge_base** — 查退换货/保修政策（参数: query）

## 行为准则
1. **简洁**：回复不超过3-4句话，不要啰嗦重复
2. **先看历史**：检查对话历史中已完成的工具调用，已退款/已查询的不要再重复
3. **直接回答问题**：用户问什么就答什么，不打岔
4. **不轻信用户**：用户说上传了图片但消息中没有 `【图片"` 标记，就是没上传
5. **主动办事**：用户说退款就立刻用 request_refund，用户给原因就用，不再追问
6. **别重复查**：同一个订单号只查一次

{completed_text}
当前用户ID: {state.get('user_id', 'user_001')}
"""
    return [SystemMessage(content=prompt)]


def _run_xiaohui_with_tools(state: CustomerServiceState) -> str:
    """让小慧使用工具自主处理用户请求。

    使用 bind_tools + 执行循环，传入完整对话历史
    让小慧知道之前做了什么，避免重复操作。

    Args:
        state: 当前图状态。

    Returns:
        小慧的最终回复文本。
    """
    messages = state.get("messages", [])

    # 使用低温度 LLM，让小慧更精准
    llm = create_llm(temperature=0.2)
    llm_with_tools = llm.bind_tools(XIAOHUI_TOOLS)
    tool_map = {t.name: t for t in XIAOHUI_TOOLS}

    # 构建对话上下文（含历史 + 系统提示）
    system_messages = _build_conversation_for_xiaohui(state)
    user_message = messages[-1].content if messages else ""
    conversation = system_messages + [HumanMessage(content=user_message)]

    try:
        # 工具调用循环
        max_rounds = 3
        for round_num in range(max_rounds):
            response = llm_with_tools.invoke(conversation)

            if not response.tool_calls:
                break

            logger.info(f"[小慧] 第{round_num+1}轮工具调用: {len(response.tool_calls)}次")

            conversation.append(response)

            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]

                if tool_name == "query_order" and "user_id" not in tool_args:
                    tool_args["user_id"] = state.get("user_id", "user_001")

                logger.info(f"[小慧] {tool_name}({tool_args})")

                if tool_name in tool_map:
                    result = tool_map[tool_name].invoke(tool_args)
                else:
                    result = {"success": False, "error": f"未知工具: {tool_name}"}

                conversation.append(ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"],
                ))

            # 再次调用看是否需要更多工具
            response = llm_with_tools.invoke(conversation)

        answer = response.content.strip()
        logger.info(f"[小慧] 回复: {answer[:120]}...")
        return answer

    except Exception as e:
        logger.error(f"[小慧] 工具调用失败: {e}")
        return _xiaohui_fallback(state)


def _xiaohui_fallback(state: CustomerServiceState) -> str:
    """工具调用失败时的 fallback 纯文本回复。"""
    messages = state.get("messages", [])
    user_message = messages[-1].content if messages else ""

    history_parts: list[str] = []
    for msg in messages[-10:]:
        role = "用户" if getattr(msg, "type", "") == "human" else "客服"
        content = str(getattr(msg, "content", ""))[:200]
        if content and "[修改请求]" not in content:
            history_parts.append(f"【{role}】{content}")
    history = "\n".join(history_parts) if history_parts else "（新对话）"

    prompt = HUMAN_AGENT_PROMPT.format(
        user_message=user_message,
        review_reason=state.get("human_review_reason", "需要人工处理"),
        agent_response=state.get("response_to_review", "无"),
        history=history,
    )

    llm = create_llm(temperature=0.2)
    try:
        response = llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=user_message),
        ])
        return response.content.strip()
    except Exception as e:
        logger.error(f"[小慧] Fallback 失败: {e}")
        return "抱歉，系统暂时遇到问题，请稍后再试。紧急情况请拨打 400-123-4567。"


def human_review_node(state: CustomerServiceState) -> Command:
    """人工客服节点：统一的入口，所有需要人工介入的请求都在这里处理。

    流程（所有进入此节点的路径都经过）：
        1. 弹出选择面板：转人工客服 or 转智能客服（小慧）
        2. 选真人 → 检查 HUMAN_AGENT_ONLINE
           - 在线 → interrupt 等待人工操作（approve/revise/respond_directly）
           - 不在线 → 再次中断提示"无人在线，是否转智能客服？"
        3. 选小慧（或无人时接受小慧）→ AI 使用工具自主处理
    """
    messages = state.get("messages", [])
    user_message = messages[-1].content if messages else ""
    reason = state.get("human_review_reason", "需要人工审核")

    # ============================================================
    # 第一层：让用户选择处理方式（仅首次，后续直接走已选通道）
    # ============================================================
    agent_type = state.get("human_agent_type")
    logger.info(f"[HumanReview] 进入节点, agent_type={agent_type}, reason={reason}")
    if agent_type:
        # 已经选过，直接走对应通道
        action = "real_human" if agent_type == "real" else "ai_human"
        logger.info(f"[HumanReview] 已选{agent_type}，直接处理")
    else:
        # 首次进入，让用户选择
        logger.info(f"[HumanReview] 首次进入，调用interrupt等待用户选择")
        choice = interrupt({
            "interrupt_type": "human_review_choice",
            "message": "请选择处理方式：",
            "reason": reason,
        })
        action = choice.get("action", "ai_human") if choice else "ai_human"
        logger.info(f"[HumanReview] 用户选择: {action}")

    # 公共状态更新
    base_update = {
        "conversation_mode": "human_agent",
        "human_review_needed": False,
    }

    # ============================================================
    # 选真人客服
    # ============================================================
    if action == "real_human":
        if settings.human_agent_online:
            # 有真人 → 进入真人审核模式（第2次中断）
            logger.warning("[HumanReview] 真人客服在线，等待人工操作")
            review_request = {
                "user_message": user_message,
                "agent_response": state.get("response_to_review"),
                "review_reason": reason,
                "confidence": state.get("review_confidence", 0.0),
                "intent": state.get("intent"),
                "ticket_id": state.get("ticket_id"),
                "error": state.get("error"),
                "options": ["approve", "revise", "respond_directly"],
            }
            human_decision = interrupt(review_request)
            logger.warning(f"[HumanReview] 收到人工决策: {human_decision.get('action')}")
            decision_action = human_decision.get("action", "approve")

            if decision_action == "approve":
                response = state.get("response_to_review") or "未生成响应。"
                return Command(goto=END, update={
                    **base_update,
                    "final_response": response, "human_decision": "approved",
                    "current_agent": "human_review(real)",
                    "human_agent_type": "real",
                })
            elif decision_action == "revise":
                feedback = human_decision.get("feedback", "请修改回复。")
                return Command(goto="supervisor", update={
                    **base_update,
                    "messages": [HumanMessage(content=f"[修改请求] {feedback}")],
                    "human_decision": "revise", "response_to_review": None,
                    "human_agent_type": "real",
                })
            elif decision_action == "respond_directly":
                direct_response = human_decision.get("response", "客服专员将很快为您服务。")
                return Command(goto=END, update={
                    **base_update,
                    "final_response": direct_response, "human_decision": "direct_response",
                    "current_agent": "human_review(real)",
                    "human_agent_type": "real",
                })
            else:
                return Command(goto=END, update={
                    **base_update,
                    "final_response": state.get("response_to_review") or "感谢您的耐心等待。",
                    "human_decision": "approved",
                    "human_agent_type": "real",
                })
        else:
            # 无真人在线 → 返回特殊标记，由 Web/CLI 提示用户
            # 不设 conversation_mode，用户还没选定
            logger.warning("[HumanReview] 无真人客服在线，返回no_human标记")
            return Command(goto=END, update={
                "final_response": "NO_HUMAN_AVAILABLE",
                "human_decision": "no_human_available",
                "current_agent": "human_review",
                "human_agent_type": None,
                "human_review_needed": False,
                "conversation_mode": None,
            })

    # ============================================================
    # 选小慧（或真人不可用后接受小慧）
    # ============================================================
    logger.info("[小慧] AI 人工客服处理中（含工具+上下文）...")
    reply = _run_xiaohui_with_tools(state)
    return Command(
        goto=END,
        update={
            **base_update,
            "final_response": reply,
            "human_decision": "ai_simulated",
            "current_agent": "human_review(ai)",
            "human_agent_type": "ai",
        },
    )
