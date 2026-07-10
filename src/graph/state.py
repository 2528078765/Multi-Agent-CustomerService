"""客服多智能体系统的状态定义。"""

from typing import Annotated, Optional, Literal, List, Dict, Any
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class CustomerServiceState(TypedDict):
    """客服多智能体系统的中心状态。

    此状态在 LangGraph StateGraph 的所有智能体和节点之间共享。
    每个智能体读取相关字段并通过 Command(update={...}) 更新它们。
    """
    # 对话消息（由 add_messages reducer 管理）
    messages: Annotated[List[BaseMessage], add_messages]

    # 用户信息
    user_id: str
    session_id: str

    # 意图与路由
    intent: Optional[Literal["qa", "ticket", "complaint", "unknown"]]
    intent_confidence: float
    current_agent: Optional[str]

    # 知识库相关
    search_query: Optional[str]
    retrieved_docs: List[Dict[str, Any]]
    knowledge_response: Optional[str]

    # 工单相关
    action_type: Optional[str]
    action_params: Dict[str, Any]
    ticket_id: Optional[str]
    ticket_status: Optional[str]

    # QA 审核相关
    response_to_review: Optional[str]
    review_confidence: float
    review_approved: bool
    review_feedback: Optional[str]

    # 人机交互（Human-in-the-loop）
    human_review_needed: bool
    human_review_reason: Optional[str]
    human_decision: Optional[str]

    # 最终响应
    final_response: Optional[str]
    response_sources: List[str]

    # 会话模式：ai=多智能体协作, human_agent=人工客服接管
    conversation_mode: Optional[Literal["ai", "human_agent"]]
    # 人工客服类型：None=未选择, ai=小慧, real=真人
    human_agent_type: Optional[Literal["ai", "real"]]

    # 元数据
    error: Optional[str]
    model_provider: Optional[str]
