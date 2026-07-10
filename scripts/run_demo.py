"""演示脚本 - 客服多智能体系统的交互式 CLI。

运行命令: python scripts/run_demo.py

功能：
- 支持多轮对话的交互式 CLI
- 展示智能体路由决策和活动
- 处理 Human-in-the-Loop 中断
- 展示跨轮次的对话记忆
"""

import sys
import os
import uuid

# 将项目根目录添加到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from rich.table import Table
from rich.markdown import Markdown
from loguru import logger

from src.graph.graph import create_customer_service_graph
from langgraph.types import Command

console = Console()

# 配置日志以显示智能体活动
logger.remove()
logger.add(
    sys.stderr,
    format="<level>{level: <8}</level> | <cyan>{name}</cyan> | <level>{message}</level>",
    level="INFO",
    colorize=True,
)


def display_welcome():
    """显示欢迎消息和使用说明。"""
    console.print(Panel.fit(
        "[bold blue]多智能体客服系统[/bold blue]\n"
        "基于 LangChain + LangGraph 构建\n\n"
        "[dim]功能: 工具调用 | 记忆管理 | StateGraph | 条件路由 | HITL[/dim]\n"
        "[dim]输入 'quit' 退出，'history' 查看对话历史[/dim]",
        border_style="blue",
    ))
    console.print()


def display_agent_activity(state):
    """显示当前活跃的智能体和路由决策。"""
    table = Table(title="智能体活动", show_header=False, border_style="dim")
    table.add_column("字段", style="cyan", width=20)
    table.add_column("值", style="white")

    if state.get("current_agent"):
        agent = state["current_agent"]
        # 区分小慧（人工客服）和 AI 助手
        if "human_review" in agent:
            table.add_row("当前智能体", "[magenta]人工客服-小慧[/magenta]")
        elif agent == "knowledge_base":
            table.add_row("当前智能体", "[cyan]AI助手-知识库[/cyan]")
        elif agent == "ticket_agent":
            table.add_row("当前智能体", "[cyan]AI助手-工单[/cyan]")
        elif agent == "qa_agent":
            table.add_row("当前智能体", "[cyan]AI助手-质检[/cyan]")
        else:
            table.add_row("当前智能体", agent)
    if state.get("intent"):
        table.add_row("意图", state["intent"])
    if state.get("intent_confidence"):
        table.add_row("置信度", f"{state['intent_confidence']:.2f}")
    if state.get("ticket_id"):
        table.add_row("工单 ID", state["ticket_id"])
    if state.get("retrieved_docs"):
        table.add_row("检索文档数", str(len(state["retrieved_docs"])))
    if state.get("review_confidence"):
        table.add_row("QA 置信度", f"{state['review_confidence']:.2f}")
    if state.get("human_review_needed"):
        table.add_row("HITL 已触发", str(state["human_review_needed"]))

    if table.row_count > 0:
        console.print(table)
        console.print()


def handle_human_review(app, config, state):
    """处理 human_review 节点的所有中断类型。

    第一层：选择 真人客服 or 智能客服（小慧）
    第二层（选真人且无人在线）：提示无人在线，是否转智能客服
    第三层（选真人且有在线）：approve/revise/respond_directly
    """
    reason = state.get("human_review_reason", "需要人工介入")

    # ============================================================
    # 第一层：选择处理方式
    # ============================================================
    console.print(Panel(
        f"[bold yellow]需要人工介入[/bold yellow]\n\n"
        f"[cyan]原因:[/cyan] {reason}\n\n"
        f"请选择处理方式：",
        title="人机交互 (HITL)",
        border_style="yellow",
    ))
    console.print("  1. [green]转人工客服[/green]（由真人客服处理）")
    console.print("  2. [blue]转智能人工客服（小慧）[/blue]（AI 模拟人工客服）")

    choice = Prompt.ask("您的选择", choices=["1", "2"], default="2")
    action = "real_human" if choice == "1" else "ai_human"

    console.print("\n[dim]正在处理...[/dim]")

    # 尝试恢复图执行
    result = None
    try:
        result = app.invoke(Command(resume={"action": action}), config=config)
    except Exception:
        pass  # 可能是中断

    # 处理 NO_HUMAN_AVAILABLE
    if result and result.get("final_response") == "NO_HUMAN_AVAILABLE":
        console.print(Panel(
            "[bold yellow]目前没有人工客服在线[/bold yellow]\n\n"
            "是否转到智能人工客服（小慧）为您服务？",
            title="提示",
            border_style="yellow",
        ))
        console.print("  1. [green]好的，转智能客服[/green]")
        console.print("  2. [red]不了，结束对话[/red]")
        choice2 = Prompt.ask("您的选择", choices=["1", "2"], default="1")
        if choice2 == "1":
            # 重新进入 human_review，这次选 AI
            result = app.invoke(initial_state={}, config=config)
            sn = app.get_state(config)
            if sn and sn.next and "human_review" in sn.next:
                # 需要再中断一次让用户选 AI
                try:
                    result = app.invoke(Command(resume={"action": "ai_human"}), config=config)
                except Exception:
                    final_sn = app.get_state(config)
                    if final_sn and final_sn.values:
                        return final_sn.values
            elif result:
                return result
        else:
            # 了结对话
            try:
                # 先进入 human_review，选 AI
                app.invoke(Command(resume={"action": "ai_human"}), config=config)
            except Exception:
                pass
            return {"final_response": "好的，如需帮助请随时联系我们。"}

    if result:
        return result

    # ============================================================
    # 第二层：检测后续中断
    # ============================================================
    new_snapshot = app.get_state(config)
    if not (new_snapshot and new_snapshot.next and "human_review" in new_snapshot.next):
        # 没有中断，也没有结果 → 异常
        if result:
            return result
        return {}

    if action == "real_human":
        # 无真人在线
        console.print(Panel(
            "[bold yellow]目前没有人工客服在线[/bold yellow]\n\n"
            "是否转到智能人工客服（小慧）为您服务？",
            title="提示",
            border_style="yellow",
        ))
        console.print("  1. [green]好的，转智能客服[/green]")
        console.print("  2. [red]不了，结束对话[/red]")
        choice2 = Prompt.ask("您的选择", choices=["1", "2"], default="1")
        try:
            result = app.invoke(Command(resume={"action": "accept_ai" if choice2 == "1" else "decline"}), config=config)
            return result
        except Exception:
            # 最后检查一次状态
            final_snapshot = app.get_state(config)
            if final_snapshot and final_snapshot.values:
                return final_snapshot.values
            return {}
    else:
        # 真人审核模式
        vals = new_snapshot.values if new_snapshot.values else {}
        console.print(Panel(
            f"[bold yellow]等待人工审核操作[/bold yellow]\n\n"
            f"[cyan]用户消息:[/cyan] {vals.get('messages', [{}])[-1].content if vals.get('messages') else 'N/A'}\n"
            f"[cyan]智能体回复:[/cyan] {vals.get('response_to_review', '未生成回复')}\n",
            title="真人审核",
            border_style="yellow",
        ))
        console.print("\n[bold]审核选项:[/bold]")
        console.print("  1. [green]批准[/green]")
        console.print("  2. [blue]修改[/blue]")
        console.print("  3. [magenta]直接回复[/magenta]")
        choice3 = Prompt.ask("选择", choices=["1", "2", "3"], default="1")
        if choice3 == "1":
            human_decision = {"action": "approve"}
        elif choice3 == "2":
            feedback = Prompt.ask("输入修改反馈")
            human_decision = {"action": "revise", "feedback": feedback}
        else:
            response = Prompt.ask("输入您的直接回复")
            human_decision = {"action": "respond_directly", "response": response}
        console.print("\n[dim]正在恢复图执行...[/dim]")
        try:
            result = app.invoke(Command(resume=human_decision), config=config)
            return result
        except Exception:
            final_snapshot = app.get_state(config)
            if final_snapshot and final_snapshot.values:
                return final_snapshot.values
            return {}

    return {}


def run_demo():
    """运行交互式演示。"""
    display_welcome()

    # 创建图
    console.print("[dim]正在初始化多智能体图...[/dim]")
    app = create_customer_service_graph()
    console.print("[green]图已就绪！[/green]\n")

    # 为本次对话生成会话 ID
    session_id = str(uuid.uuid4())[:8]
    user_id = "user_001"
    thread_id = f"session_{session_id}"

    config = {"configurable": {"thread_id": thread_id}}

    console.print(f"[dim]会话: {session_id} | 用户: {user_id}[/dim]\n")
    console.print("[bold]试试这些示例:[/bold]")
    console.print("  - '你们支持哪些支付方式？' (问答)")
    console.print("  - '我要退款订单 ORD-2024-001' (工单)")
    console.print("  - '你们的产品太差了，我要投诉！' (HITL)")
    console.print("  - '你们的退货政策是什么？' (问答)")
    console.print("  - '查一下我的订单 ORD-2024-002' (工单)")
    console.print()

    # 初始状态
    initial_state = {
        "messages": [],
        "user_id": user_id,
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
        "model_provider": None,
    }

    turn_count = 0

    while True:
        # 获取用户输入
        user_input = Prompt.ask("\n[bold green]你[/bold green]")

        if user_input.lower() in ["quit", "exit", "q"]:
            console.print("[dim]再见！[/dim]")
            break

        if user_input.lower() == "history":
            # 显示对话历史
            state = app.get_state(config)
            if state and state.values.get("messages"):
                console.print(Panel(
                    "\n\n".join([
                        f"{'[用户]' if isinstance(m, type(m)) and m.type == 'human' else '[AI]'} {m.content}"
                        for m in state.values["messages"]
                    ]),
                    title="对话历史",
                    border_style="blue",
                ))
            else:
                console.print("[dim]暂无对话历史。[/dim]")
            continue

        turn_count += 1
        console.print(f"\n[dim]--- 第 {turn_count} 轮 ---[/dim]")

        # 将用户消息添加到状态
        from langchain_core.messages import HumanMessage
        initial_state["messages"] = [HumanMessage(content=user_input)]

        result = None
        try:
            result = app.invoke(initial_state, config=config)
        except Exception:
            pass  # 可能是中断，下面统一检查

        # 统一检查状态
        state_snapshot = app.get_state(config)
        if state_snapshot and state_snapshot.next and "human_review" in state_snapshot.next:
            console.print("\n[yellow]需要人工介入...[/yellow]")
            result = handle_human_review(app, config, state_snapshot.values)

        # 显示智能体活动和最终回复
        if result:
            display_agent_activity(result)
            final_response = result.get("final_response", "未生成回复。")
            agent = result.get("current_agent", "")
            if "human_review" in agent:
                title = "[bold magenta]人工客服-小慧[/bold magenta]"
            else:
                title = "[bold blue]AI助手[/bold blue]"
            console.print(Panel(
                Markdown(final_response),
                title=title,
                border_style="blue",
            ))


if __name__ == "__main__":
    run_demo()
