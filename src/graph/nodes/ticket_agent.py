"""工单智能体节点 - 使用工具调用处理可执行的请求。

使用 LangChain 的工具调用能力 + 多轮循环来处理用户请求，
支持连续调用多个工具（如先查订单、再退款）。
"""

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langgraph.types import Command
from langgraph.graph import END
from loguru import logger

from src.graph.state import CustomerServiceState
from src.graph.tools.ticket_tools import ticket_tools
from src.models.llm_factory import get_llm_for_agent
from config.prompts import TICKET_AGENT_PROMPT


def ticket_agent_node(state: CustomerServiceState) -> Command:
    """工单智能体节点：使用工具调用处理可执行的请求。

    支持多轮工具调用循环（最多 3 轮），可以连续执行
    查询订单 → 退款 等需要多个步骤的操作。

    流程：
        1. 绑定工具到 LLM
        2. LLM 决定调用哪些工具
        3. 执行工具调用，将结果反馈给 LLM
        4. 如果还需要更多工具，重复步骤 2-3
        5. 基于所有工具结果生成最终回复
        6. 路由到 QA 智能体审核
    """
    messages = state.get("messages", [])
    user_message = messages[-1].content if messages else ""
    user_id = state.get("user_id", "user_001")

    logger.info(f"[TicketAgent] 正在处理: {user_message[:100]}...")

    llm = get_llm_for_agent("ticket_agent")
    llm_with_tools = llm.bind_tools(ticket_tools)
    tool_map = {t.name: t for t in ticket_tools}

    system_prompt = TICKET_AGENT_PROMPT.format(input=user_message)
    system_prompt += f"\n\n当前用户 ID: {user_id}。用户说退款就给退款，不要只查不办。"

    state_updates: dict = {
        "current_agent": "ticket_agent",
        "action_type": None,
    }

    try:
        # 构建对话
        conversation = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message),
        ]

        # ============================================================
        # 多轮工具调用循环（最多 3 轮）
        # ============================================================
        response = llm_with_tools.invoke(conversation)
        max_rounds = 3

        for round_num in range(max_rounds):
            if not response.tool_calls:
                break

            logger.info(f"[TicketAgent] 第{round_num+1}轮，请求了 {len(response.tool_calls)} 次工具调用")

            conversation.append(response)

            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]

                if tool_name == "query_order" and "user_id" not in tool_args:
                    tool_args["user_id"] = user_id

                logger.info(f"[TicketAgent] 调用: {tool_name}({tool_args})")

                if tool_name in tool_map:
                    result = tool_map[tool_name].invoke(tool_args)
                else:
                    result = {"success": False, "error": f"未知工具: {tool_name}"}

                # 记录关键操作
                if tool_name == "request_refund" and isinstance(result, dict):
                    if result.get("success"):
                        state_updates["ticket_id"] = result.get("refund_id")
                        state_updates["action_type"] = "refund"
                elif tool_name == "create_ticket" and isinstance(result, dict):
                    if result.get("success"):
                        state_updates["ticket_id"] = result.get("ticket", {}).get("ticket_id")
                        state_updates["action_type"] = "create_ticket"

                conversation.append(ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"],
                ))

            # 再次调用，看是否需要更多工具
            response = llm_with_tools.invoke(conversation)

        # 最终回复
        answer = response.content.strip()
        logger.info(f"[TicketAgent] 最终回复: {answer[:120]}...")

        state_updates["response_to_review"] = answer
        state_updates["ticket_status"] = "processed"

        return Command(goto="qa_agent", update=state_updates)

    except Exception as e:
        logger.error(f"[TicketAgent] 错误: {e}")
        state_updates["error"] = str(e)
        state_updates["human_review_needed"] = True
        state_updates["human_review_reason"] = f"工单智能体错误: {e}"
        # 只在有真人客服时才转人工审核
        from config.settings import settings
        if settings.human_agent_online:
            return Command(goto="human_review", update=state_updates)
        else:
            state_updates["final_response"] = "抱歉，系统处理您的请求时出现了问题，请稍后再试。如有紧急情况，请拨打 400-123-4567。"
            return Command(goto=END, update=state_updates)
