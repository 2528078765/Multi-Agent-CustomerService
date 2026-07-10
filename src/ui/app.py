"""客服多智能体系统的 Streamlit Web 界面。

运行命令: streamlit run src/ui/app.py
"""

import sys
import os
import uuid
import base64
from io import BytesIO
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from loguru import logger

from src.graph.graph import create_customer_service_graph
from src.models.vision import analyze_image, encode_bytes_to_base64
from config.settings import settings

# 配置日志
logger.remove()
logger.add(sys.stderr, level="INFO")


def get_graph():
    """获取或创建图单例。"""
    if "graph" not in st.session_state:
        st.session_state.graph = create_customer_service_graph()
    return st.session_state.graph


def init_session():
    """初始化会话状态。"""
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"session_{str(uuid.uuid4())[:8]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_review" not in st.session_state:
        st.session_state.pending_review = None
    if "uploaded_images" not in st.session_state:
        st.session_state.uploaded_images = []  # [(bytes, filename), ...]
    if "activity_log" not in st.session_state:
        st.session_state.activity_log = []
    if "processing" not in st.session_state:
        st.session_state.processing = False
    if "request_id" not in st.session_state:
        st.session_state.request_id = None


def main():
    st.set_page_config(
        page_title="智能客服系统",
        page_icon="🎧",
        layout="wide",
    )

    init_session()

    # 标题
    st.title("多智能体客服系统")
    st.caption("基于 LangChain + LangGraph | Supervisor 模式 | 4 个智能体")

    # 侧边栏
    with st.sidebar:
        st.header("配置")

        model_provider = st.selectbox(
            "模型提供商",
            ["deepseek", "qwen", "zhipu", "wenxin"],
            index=0,
            help="选择本次会话使用的 LLM 提供商",
        )

        st.divider()

        # ============================================================
        # 图片上传区域
        # ============================================================
        st.header("📷 上传图片")
        st.caption("上传图片后，千问视觉模型会自动分析图片内容并附加到消息中")

        uploaded_files = st.file_uploader(
            "选择图片文件",
            type=["png", "jpg", "jpeg", "gif", "webp", "bmp"],
            accept_multiple_files=True,
            key="image_uploader",
            help="支持 PNG、JPG、JPEG、GIF、WebP、BMP 格式",
        )

        if uploaded_files:
            for uploaded_file in uploaded_files:
                # 避免重复添加
                existing_names = [name for _, name in st.session_state.uploaded_images]
                if uploaded_file.name not in existing_names:
                    image_bytes = uploaded_file.read()
                    st.session_state.uploaded_images.append((image_bytes, uploaded_file.name))

        # 显示已上传的图片
        if st.session_state.uploaded_images:
            st.caption(f"已上传 {len(st.session_state.uploaded_images)} 张图片：")
            cols = st.columns(min(len(st.session_state.uploaded_images), 3))
            for i, (img_bytes, name) in enumerate(st.session_state.uploaded_images):
                with cols[i % 3]:
                    try:
                        st.image(img_bytes, caption=name, use_container_width=True)
                    except Exception:
                        st.text(f"📎 {name}")

            if st.button("清空图片", key="clear_images"):
                st.session_state.uploaded_images = []
                st.rerun()

        st.divider()

        st.header("会话信息")
        st.text(f"会话: {st.session_state.session_id}")
        st.text(f"用户: user_001")

        if st.button("新会话"):
            st.session_state.session_id = f"session_{str(uuid.uuid4())[:8]}"
            st.session_state.messages = []
            st.session_state.pending_review = None
            st.session_state.uploaded_images = []
            st.session_state.activity_log = []
            st.session_state.processing = False
            st.rerun()

        st.divider()

        st.header("示例问题")
        examples = [
            "你们支持哪些支付方式？",
            "我要退款订单 ORD-2024-001",
            "你们的产品太差了，我要投诉！",
            "你们的退货政策是什么？",
            "查一下我的订单 ORD-2024-002",
            "配送需要多长时间？",
        ]
        is_busy = st.session_state.processing or st.session_state.pending_review is not None
        for example in examples:
            if st.button(example, key=f"example_{example}", disabled=is_busy):
                rid = str(uuid.uuid4())[:8]
                st.session_state.pending_input = example
                st.session_state.processing = True
                st.session_state.request_id = rid
                st.rerun()

        st.divider()
        st.header("系统架构")
        st.markdown("""
        ```
        START -> Supervisor（主管）
                   |-> Knowledge Base（知识库）-> QA -> END
                   |-> Ticket Agent（工单）-> QA -> END
                   |-> Human Review（小慧 AI）-> END
                   |-> END（低置信度）
        ```
        """)

    # 主聊天区域
    col1, col2 = st.columns([3, 1])

    with col1:
        # 显示聊天消息
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                # 显示消息中附带的图片
                if "images" in message and message["images"]:
                    for img_data in message["images"]:
                        st.image(img_data["bytes"], caption=img_data["name"], width=200)
                if "metadata" in message and message["metadata"]:
                    meta = message["metadata"]
                    if meta.get("intent"):
                        st.caption(
                            f"意图: {meta['intent']} | 置信度: {meta.get('confidence', 0):.2f} "
                            f"| {meta.get('speaker', meta.get('agent', 'N/A'))}"
                        )

        # 人机交互面板（统一处理所有 human_review 中断）
        if st.session_state.pending_review:
            review = st.session_state.pending_review
            review_type = review.get("type", "choice")

            with st.chat_message("assistant", avatar="⚠️"):
                if review_type == "no_human_available":
                    st.warning("目前没有人工客服在线")
                    st.write("是否转到智能人工客服（小慧）为您服务？")
                    col_y, col_n = st.columns(2)
                    with col_y:
                        if st.button("好的，转智能客服", key="accept_ai"):
                            st.session_state.pending_review = None
                            st.session_state.pending_input = "请转接智能客服"
                            st.rerun()
                    with col_n:
                        if st.button("不了，结束对话", key="decline_choice"):
                            st.session_state.pending_review = None
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": "好的，如需帮助请随时联系我们。",
                                "metadata": {},
                            })
                            st.rerun()

                elif review_type == "real_human":
                    st.warning("等待人工客服操作")
                    st.write(f"**原因:** {review.get('reason', '需要人工审核')}")
                    st.write(f"**智能体回复:** {review.get('response', 'N/A')}")
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        if st.button("批准", key="approve"):
                            resume_human_review("approve")
                    with col_b:
                        if st.button("修改", key="revise"):
                            resume_human_review("revise", st.session_state.get("revise_feedback", ""))
                    with col_c:
                        if st.button("直接回复", key="direct"):
                            resume_human_review("respond_directly", st.session_state.get("direct_response", ""))
                    if st.session_state.get("show_revise_input"):
                        st.text_input("修改反馈:", key="revise_feedback")
                    if st.session_state.get("show_direct_input"):
                        st.text_input("您的回复:", key="direct_response")

                else:
                    # 默认：选择面板（转人工 or 小慧）
                    st.warning("需要人工介入")
                    st.write(f"**原因:** {review.get('reason', '用户请求')}")
                    st.write("请选择处理方式：")
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("👤 转人工客服", key="real_human"):
                            resume_human_review("real_human")
                    with col2:
                        if st.button("🤖 转智能客服（小慧）", key="ai_human"):
                            resume_human_review("ai_human")

        # 聊天输入框（处理中或有待处理的中断时禁用）
        is_busy = st.session_state.processing or st.session_state.pending_review is not None
        placeholder = "正在处理中，请稍候..." if st.session_state.processing else "请先完成上方的选择..."
        user_input = st.chat_input(
            placeholder if is_busy else "输入您的消息...",
            disabled=is_busy,
        )

        # 处理示例问题点击
        if hasattr(st.session_state, "pending_input"):
            user_input = st.session_state.pending_input
            del st.session_state.pending_input

        if user_input:
            process_message(user_input)

    with col2:
        # 活动日志
        st.subheader("活动日志")
        for entry in reversed(st.session_state.activity_log[-10:]):
            st.text(entry)


def process_message(user_input: str):
    """处理用户消息（含可选的图片附件）。

    如果用户上传了图片，先使用千问视觉模型分析图片，
    将分析结果附加到消息中，再发送给智能体系统处理。
    """
    # request_id 原子消费：快速双击时只有第一下能拿到，后续的会被跳过
    rid = st.session_state.get("request_id")
    if not rid:
        return  # 没有待处理的请求（可能是重复 rerun）
    st.session_state.request_id = None
    st.session_state.processing = True

    app = get_graph()
    config = {"configurable": {"thread_id": f"{st.session_state.session_id}_{rid}"}}

    # 获取已上传的图片
    images_to_send = st.session_state.uploaded_images.copy()

    # 构建增强后的消息文本
    enhanced_input = user_input

    # 如果有图片附件，使用千问视觉模型分析
    if images_to_send:
        with st.spinner(f"🔍 千问视觉模型正在分析 {len(images_to_send)} 张图片..."):
            image_analyses = []
            for img_bytes, img_name in images_to_send:
                img_base64 = encode_bytes_to_base64(img_bytes)
                # 结合用户消息作为上下文进行分析
                analysis = analyze_image(img_base64, context=user_input)
                image_analyses.append(f'【图片"{img_name}"分析结果】\n{analysis}')

            # 将图片分析结果附加到用户消息后面
            analysis_text = "\n\n---\n" + "\n\n".join(image_analyses)
            enhanced_input = user_input + analysis_text

    # 将用户消息（含可能的图片分析结果）添加到聊天
    st.session_state.messages.append({
        "role": "user",
        "content": user_input,  # 聊天区显示原始消息
        "images": [{"bytes": img_bytes, "name": name} for img_bytes, name in images_to_send] if images_to_send else [],
    })

    # 清空已上传图片
    st.session_state.uploaded_images = []

    # 构建初始状态（使用增强后的消息，包含图片分析结果）
    initial_state = {
        "messages": [HumanMessage(content=enhanced_input)],
        "user_id": "user_001",
        "session_id": st.session_state.session_id,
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
        "model_provider": st.session_state.get("model_provider", "deepseek"),
    }

    with st.spinner("处理中..."):
        result = None
        try:
            result = app.invoke(initial_state, config=config)
        except Exception:
            pass  # 可能是中断异常，下面统一检查状态

        # 统一检查图状态（不依赖异常类型）
        state_snapshot = app.get_state(config)
        logger.info(f"[UI] process_message next={state_snapshot.next if state_snapshot else None}")
        if state_snapshot and state_snapshot.next and "human_review" in state_snapshot.next:
            # 图在 human_review 中断
            vals = state_snapshot.values if state_snapshot.values else {}
            st.session_state.pending_review = {
                "type": "choice",
                "reason": vals.get("human_review_reason", "需要人工介入"),
                "response": vals.get("response_to_review"),
                "config": config,
            }
            st.session_state.messages.append({
                "role": "assistant",
                "content": "需要人工介入，请在下方面板中选择处理方式。",
                "metadata": {"agent": "human_review"},
            })
        elif result:
            # 流程正常结束
            _show_final_response(result)
            st.session_state.activity_log.append(
                f"[{result.get('current_agent', '?')}] "
                f"意图={result.get('intent', '?')} "
                f"置信度={result.get('intent_confidence', 0):.2f}"
            )
        else:
            # 既没有中断也没有结果，可能出错了
            st.session_state.messages.append({
                "role": "assistant",
                "content": "系统处理异常，请重试。",
                "metadata": {},
            })

    st.session_state.processing = False
    st.rerun()


def resume_human_review(action: str, extra: str = ""):
    """统一的 human_review 恢复处理。

    支持三层中断：
    - choice: select real_human or ai_human
    - no_human_available: accept_ai or decline
    - real_human: approve, revise, respond_directly
    """
    st.session_state.processing = True

    app = get_graph()
    review = st.session_state.pending_review
    config = review["config"]

    # 构建 resume 数据
    if action in ("approve", "revise", "respond_directly"):
        decision = {"action": action}
        if action == "revise":
            if extra:
                decision["feedback"] = extra
            else:
                st.session_state.show_revise_input = True
                return
        elif action == "respond_directly":
            if extra:
                decision["response"] = extra
            else:
                st.session_state.show_direct_input = True
                return
    else:
        decision = {"action": action}

    with st.spinner("处理中..."):
        result = None
        try:
            result = app.invoke(Command(resume=decision), config=config)
        except Exception:
            pass  # 可能是二次中断

        # 统一检查状态
        state_snapshot = app.get_state(config)
        logger.info(f"[UI] resume action={action}, next={state_snapshot.next if state_snapshot else None}, has_result={result is not None}")

        if state_snapshot and state_snapshot.next and "human_review" in state_snapshot.next:
            # 仍在 human_review → 二次中断
            vals = state_snapshot.values if state_snapshot.values else {}
            logger.info(f"[UI] 二次中断, action={action}, reason={vals.get('human_review_reason', '?')}")
            if action == "real_human":
                st.session_state.pending_review = {
                    "type": "no_human_available",
                    "config": config,
                }
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "目前没有人工客服在线，请在下方面板中选择。",
                    "metadata": {},
                })
            else:
                st.session_state.pending_review = {
                    "type": "real_human",
                    "reason": vals.get("human_review_reason", "需要人工审核"),
                    "response": vals.get("response_to_review", "N/A"),
                    "config": config,
                }
        elif result:
            # 检查 NO_HUMAN_AVAILABLE 标记
            if result.get("final_response") == "NO_HUMAN_AVAILABLE":
                st.session_state.pending_review = {
                    "type": "no_human_available",
                    "config": config,
                }
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "目前没有人工客服在线。",
                    "metadata": {},
                })
            else:
                # 流程正常结束
                _show_final_response(result)
                st.session_state.pending_review = None
            st.session_state.show_revise_input = False
            st.session_state.show_direct_input = False
        else:
            # 既没中断也没结果 → 可能已结束，检查最终状态
            final_state = app.get_state(config)
            if final_state and final_state.values:
                final_response = final_state.values.get("final_response", "")
                if final_response:
                    _show_final_response(final_state.values)
                    st.session_state.pending_review = None
                else:
                    st.warning("操作已完成，请继续输入。")
                    st.session_state.pending_review = None
            else:
                st.warning("操作已完成，请继续输入。")
                st.session_state.pending_review = None

    st.session_state.processing = False
    st.rerun()


def _show_final_response(result: dict):
    """显示最终回复。处理 NO_HUMAN_AVAILABLE 等特殊标记。"""
    response = result.get("final_response", "")
    if response == "NO_HUMAN_AVAILABLE":
        # 无人在线标记 → 不显示为消息，pending_review 已在调用处设置
        return
    if response:
        agent = result.get("current_agent", "AI助手")
        if "human_review" in agent:
            speaker = "人工客服-小慧"
        else:
            speaker = f"AI助手-{agent}"
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "metadata": {
                "intent": result.get("intent"),
                "confidence": result.get("intent_confidence"),
                "agent": result.get("current_agent"),
                "speaker": speaker,
            },
        })


if __name__ == "__main__":
    main()
