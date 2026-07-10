"""图构建 - 构建并编译 LangGraph StateGraph。

这是多智能体系统的核心。它将所有智能体节点组装成一个 StateGraph，
通过 Command API 实现条件路由，并使用 checkpointer 编译以支持 HITL。
"""

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from loguru import logger

from src.graph.state import CustomerServiceState
from src.graph.nodes import (
    supervisor_node,
    knowledge_base_node,
    ticket_agent_node,
    qa_agent_node,
    human_review_node,
)


def create_customer_service_graph():
    """创建并编译客服多智能体图。

    图结构：
        START -> supervisor -> [knowledge_base | ticket_agent | human_review | END]
                   knowledge_base -> qa_agent -> [END | human_review | supervisor]
                   ticket_agent -> qa_agent -> [END | human_review | supervisor]
                   human_review -> [END | supervisor]

    所有路由都在节点内通过 Command API (goto=...) 处理，
    因此不需要显式的 conditional_edges。

    Returns:
        编译后的 LangGraph 应用，包含 MemorySaver checkpointer
        和 InMemoryStore（用于长期记忆）。
    """
    logger.info("[Graph] 正在构建客服状态图...")

    # 创建状态图
    workflow = StateGraph(CustomerServiceState)

    # 添加所有智能体节点
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("knowledge_base", knowledge_base_node)
    workflow.add_node("ticket_agent", ticket_agent_node)
    workflow.add_node("qa_agent", qa_agent_node)
    workflow.add_node("human_review", human_review_node)

    # 定义入口点
    # 所有路由由各节点内的 Command API 处理
    workflow.add_edge(START, "supervisor")

    # 创建 checkpointer 用于短期记忆（对话历史）
    # 和 HITL interrupt 支持
    checkpointer = MemorySaver()

    # 创建 store 用于长期记忆（用户画像、工单历史）
    store = InMemoryStore()

    # 编译图
    app = workflow.compile(
        checkpointer=checkpointer,
        store=store,
    )

    logger.info("[Graph] 图编译成功，已配置 MemorySaver + InMemoryStore")
    return app


# 创建单例实例供导入使用
app = create_customer_service_graph()
