"""知识库节点 - 基于 RAG 的问答。

在知识库中搜索相关信息，使用检索到的上下文生成回复。
生成后路由到 QA 智能体进行质量审核。
"""

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.types import Command
from langgraph.graph import END
from loguru import logger

from src.graph.state import CustomerServiceState
from src.graph.tools.knowledge_tools import search_knowledge_base
from src.models.llm_factory import get_llm_for_agent
from config.prompts import KNOWLEDGE_BASE_PROMPT


def knowledge_base_node(state: CustomerServiceState) -> Command:
    """知识库节点：使用 RAG 搜索并回答用户问题。

    流程：
        1. 使用用户查询搜索知识库
        2. 如果找到结果：使用 LLM 结合上下文生成回答
        3. 如果未找到结果：路由到人工审核
        4. 将回复路由到 QA 智能体进行质量检查
    """
    search_query = state.get("search_query", "")
    if not search_query:
        # 回退：使用最新的用户消息
        messages = state.get("messages", [])
        search_query = messages[-1].content if messages else ""

    logger.info(f"[KnowledgeBase] 正在搜索: {search_query[:100]}...")

    # 直接调用搜索工具（不通过 LLM 工具调用）
    search_results = search_knowledge_base.invoke({"query": search_query})

    # 更新状态中的检索结果
    state_updates = {
        "retrieved_docs": search_results,
        "current_agent": "knowledge_base",
    }

    if not search_results:
        # 未找到相关文档 -> 让 LLM 直接回答（不转人工）
        logger.warning("[KnowledgeBase] 未找到结果，由LLM直接回答")
        llm = get_llm_for_agent("knowledge_base")
        try:
            response = llm.invoke([
                SystemMessage(content="你是电商客服助手。用户问的问题不在知识库中，请直接友好地回答。如果跟电商无关，简单告知即可。"),
                HumanMessage(content=search_query),
            ])
            answer = response.content
            logger.info(f"[KnowledgeBase] LLM直接回复: {answer[:100]}...")
            state_updates["knowledge_response"] = answer
            state_updates["response_to_review"] = answer
            return Command(goto="qa_agent", update=state_updates)
        except Exception as e:
            logger.error(f"[KnowledgeBase] LLM直接回复出错: {e}")
            state_updates["final_response"] = "抱歉，我暂时无法回答这个问题。请问还有其他可以帮助您的吗？"
            return Command(goto=END, update=state_updates)

    # 从搜索结果构建上下文
    context = "\n\n".join([
        f"[来源: {doc.get('section', '知识库')} | 主题: {doc.get('title', '')} | 评分: {doc['score']:.2f}]\n{doc['content']}"
        for doc in search_results
    ])

    # 使用 LLM 生成回复
    llm = get_llm_for_agent("knowledge_base")
    prompt = KNOWLEDGE_BASE_PROMPT.format(context=context, question=search_query)

    try:
        response = llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=search_query),
        ])

        answer = response.content
        logger.info(f"[KnowledgeBase] 已生成回复: {answer[:100]}...")

        state_updates["knowledge_response"] = answer
        state_updates["response_to_review"] = answer
        state_updates["response_sources"] = [doc.get("section", "知识库") for doc in search_results]

        # 路由到 QA 智能体进行质量审核
        return Command(goto="qa_agent", update=state_updates)

    except Exception as e:
        logger.error(f"[KnowledgeBase] 生成回复时出错: {e}")
        state_updates["final_response"] = "抱歉，系统处理时出现了问题，请稍后再试。"
        return Command(goto=END, update=state_updates)
