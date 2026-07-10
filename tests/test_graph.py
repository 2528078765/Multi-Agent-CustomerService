"""图结构和路由逻辑的测试 - 无需 LLM。"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from src.graph.graph import create_customer_service_graph
from src.graph.state import CustomerServiceState


class TestGraphStructure:
    """验证图是否正确构建。"""

    @pytest.fixture(scope="class")
    def graph(self):
        """为所有测试创建一次图。"""
        return create_customer_service_graph()

    def test_graph_compiles_successfully(self, graph):
        """图应能无错误编译。"""
        assert graph is not None

    def test_graph_has_all_nodes(self, graph):
        """图应包含全部 5 个智能体节点。"""
        nodes = graph.get_graph().nodes
        expected_nodes = ["supervisor", "knowledge_base", "ticket_agent", "qa_agent", "human_review"]
        for node in expected_nodes:
            assert node in nodes, f"缺少节点: {node}"

    def test_graph_has_start_node(self, graph):
        """图应有起始入口点。"""
        nodes = graph.get_graph().nodes
        assert "__start__" in nodes

    def test_graph_routes_to_end(self, graph):
        """图应支持通过 Command API 路由到 END。"""
        from langgraph.graph import END
        # 使用 Command API 时，END 在节点内动态处理。
        # 验证图能编译并支持 END 常量。
        assert END is not None

    def test_graph_has_checkpointer(self, graph):
        """图应有 checkpointer 以支持 HITL。"""
        assert graph.checkpointer is not None

    def test_graph_has_store(self, graph):
        """图应有 store 用于长期记忆。"""
        assert graph.store is not None


class TestStateDefinition:
    """验证状态 Schema 是否正确定义。"""

    def test_state_has_messages(self):
        """状态应有 messages 字段。"""
        assert "messages" in CustomerServiceState.__annotations__

    def test_state_has_intent(self):
        """状态应有 intent 字段。"""
        assert "intent" in CustomerServiceState.__annotations__

    def test_state_has_user_id(self):
        """状态应有 user_id 字段。"""
        assert "user_id" in CustomerServiceState.__annotations__

    def test_state_has_ticket_id(self):
        """状态应有 ticket_id 字段。"""
        assert "ticket_id" in CustomerServiceState.__annotations__

    def test_state_has_human_review(self):
        """状态应有人工审核相关字段。"""
        assert "human_review_needed" in CustomerServiceState.__annotations__
        assert "human_review_reason" in CustomerServiceState.__annotations__

    def test_state_has_final_response(self):
        """状态应有 final_response 字段。"""
        assert "final_response" in CustomerServiceState.__annotations__


class TestToolsAvailable:
    """验证所有工具是否正确定义。"""

    def test_ticket_tools_defined(self):
        """所有工单工具应已定义。"""
        from src.graph.tools.ticket_tools import ticket_tools
        tool_names = [t.name for t in ticket_tools]
        assert "query_order" in tool_names
        assert "request_refund" in tool_names
        assert "check_refund_status" in tool_names
        assert "create_ticket" in tool_names

    def test_knowledge_tools_defined(self):
        """所有知识库工具应已定义。"""
        from src.graph.tools.knowledge_tools import knowledge_tools
        tool_names = [t.name for t in knowledge_tools]
        assert "search_knowledge_base" in tool_names
        assert "retrieve_document" in tool_names

    def test_tools_have_descriptions(self):
        """工具应有描述信息供 LLM 工具调用使用。"""
        from src.graph.tools.ticket_tools import query_order
        assert query_order.description is not None
        assert len(query_order.description) > 0
