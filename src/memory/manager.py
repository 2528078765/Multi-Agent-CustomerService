"""记忆管理器 - 短期记忆和长期记忆的统一接口。

短期记忆：通过 LangGraph Checkpointer (MemorySaver) 管理对话历史
长期记忆：通过 LangGraph Store (InMemoryStore) 管理用户画像和工单历史
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
from loguru import logger

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langchain_core.messages import BaseMessage


class MemoryManager:
    """客服系统的统一记忆管理。

    提供清晰的接口管理：
    - 短期记忆：对话历史（通过 checkpointer）
    - 长期记忆：用户画像、工单历史、偏好（通过 store）
    """

    def __init__(self, checkpointer: MemorySaver = None, store: InMemoryStore = None):
        self.checkpointer = checkpointer or MemorySaver()
        self.store = store or InMemoryStore()
        logger.info("[Memory] 记忆管理器已初始化，使用 MemorySaver + InMemoryStore")

    def get_user_context(self, user_id: str) -> Dict[str, Any]:
        """获取长期用户上下文（画像、工单、偏好）。

        Args:
            user_id: 用户唯一标识。

        Returns:
            包含用户画像、工单历史和偏好的字典。
        """
        try:
            profile = self.store.get(namespace=("users", user_id), key="profile")
            tickets = self.store.get(namespace=("users", user_id), key="tickets")
            preferences = self.store.get(namespace=("users", user_id), key="preferences")
        except Exception:
            # InMemoryStore 可能使用不同的 API
            profile = None
            tickets = None
            preferences = None

        return {
            "profile": profile,
            "tickets": tickets if isinstance(tickets, list) else [],
            "preferences": preferences if isinstance(preferences, dict) else {},
        }

    def save_interaction(self, user_id: str, interaction: Dict[str, Any]):
        """将一次交互保存到长期记忆。

        更新用户画像（交互次数、常见意图），
        并在适用时存储工单信息。

        Args:
            user_id: 用户唯一标识。
            interaction: 包含交互详情的字典（intent、ticket_id、satisfaction 等）
        """
        # 获取现有画像
        context = self.get_user_context(user_id)
        profile = context["profile"] or {
            "user_id": user_id,
            "created_at": interaction.get("timestamp", datetime.now().isoformat()),
            "interaction_count": 0,
            "common_intents": [],
            "avg_satisfaction": 0.0,
        }

        # 更新交互次数
        profile["interaction_count"] = profile.get("interaction_count", 0) + 1

        # 跟踪常见意图
        intent = interaction.get("intent")
        if intent:
            intents = profile.get("common_intents", [])
            if intent not in intents:
                intents.append(intent)
                profile["common_intents"] = intents

        # 更新满意度评分（指数移动平均）
        satisfaction = interaction.get("satisfaction")
        if satisfaction is not None:
            current = profile.get("avg_satisfaction", 0.0)
            profile["avg_satisfaction"] = current * 0.7 + satisfaction * 0.3

        profile["last_interaction"] = interaction.get("timestamp", datetime.now().isoformat())

        # 保存更新后的画像
        try:
            self.store.put(namespace=("users", user_id), key="profile", value=profile)
        except Exception as e:
            logger.debug(f"[Memory] Store API 提示: {e}")

        # 如果有工单则保存
        ticket_id = interaction.get("ticket_id")
        if ticket_id:
            tickets = context["tickets"]
            tickets.append({
                "ticket_id": ticket_id,
                "type": interaction.get("action_type"),
                "timestamp": interaction.get("timestamp", datetime.now().isoformat()),
                "status": interaction.get("ticket_status", "open"),
            })
            # 只保留最近 50 条工单
            if len(tickets) > 50:
                tickets = tickets[-50:]
            try:
                self.store.put(namespace=("users", user_id), key="tickets", value=tickets)
            except Exception as e:
                logger.debug(f"[Memory] Store 工单提示: {e}")

        logger.info(f"[Memory] 已保存用户 {user_id} 的交互（总计: {profile['interaction_count']}）")

    def get_conversation_summary(self, user_id: str) -> str:
        """生成用户历史的简要摘要，供智能体上下文使用。

        Args:
            user_id: 用户唯一标识。

        Returns:
            用户画像和历史的简要文本摘要。
        """
        context = self.get_user_context(user_id)
        profile = context["profile"]

        if not profile:
            return "新用户，无历史交互记录。"

        parts = [
            f"用户有 {profile.get('interaction_count', 0)} 次历史交互。",
            f"常见意图: {', '.join(profile.get('common_intents', [])) or '无'}",
        ]

        if context["tickets"]:
            parts.append(f"有 {len(context['tickets'])} 条工单记录。")

        avg_sat = profile.get("avg_satisfaction", 0)
        if avg_sat > 0:
            parts.append(f"平均满意度: {avg_sat:.1f}/5.0")

        return " ".join(parts)


# 单例实例
memory_manager = MemoryManager()
