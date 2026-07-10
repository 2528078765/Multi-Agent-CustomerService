"""基于 RAG 的知识库问答工具。

从 data/knowledge/faq.md 加载 FAQ 数据，使用关键词匹配检索。
后续阶段将升级为 ChromaDB 向量检索。
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
from langchain_core.tools import tool
from loguru import logger


# ============================================================
# 知识库数据（从 faq.md 动态加载）
# ============================================================

_knowledge_entries: List[Dict[str, Any]] = []
_loaded: bool = False


def _load_faq() -> List[Dict[str, Any]]:
    """从 faq.md 文件加载 FAQ 条目。"""
    global _knowledge_entries, _loaded

    if _loaded:
        return _knowledge_entries

    faq_path = Path(__file__).parent.parent.parent.parent / "data" / "knowledge" / "faq.md"
    if not faq_path.exists():
        logger.warning(f"[Knowledge] 未找到 FAQ 文件: {faq_path}")
        _loaded = True
        return _knowledge_entries

    content = faq_path.read_text(encoding="utf-8")
    logger.info(f"[Knowledge] 已从 {faq_path} 加载 FAQ（{len(content)} 字符）")

    # 按 ### 标题解析 FAQ 条目
    entries: List[Dict[str, Any]] = []
    current_title: Optional[str] = None
    current_section: Optional[str] = None
    current_lines: List[str] = []

    for line in content.split("\n"):
        stripped = line.strip()
        if stripped.startswith("## ") and not stripped.startswith("### "):
            current_section = stripped.lstrip("# ").strip()
        elif stripped.startswith("### "):
            if current_title and current_lines:
                entries.append({
                    "id": f"faq_{len(entries) + 1:03d}",
                    "title": current_title,
                    "content": "\n".join(current_lines).strip(),
                    "section": current_section or "通用",
                })
            current_title = stripped.lstrip("# ").strip()
            current_lines = []
        elif current_title and stripped:
            current_lines.append(stripped)

    # 保存最后一条
    if current_title and current_lines:
        entries.append({
            "id": f"faq_{len(entries) + 1:03d}",
            "title": current_title,
            "content": "\n".join(current_lines).strip(),
            "section": current_section or "通用",
        })

    _knowledge_entries = entries
    _loaded = True
    logger.info(f"[Knowledge] 解析出 {len(entries)} 个 FAQ 条目")
    return entries


def _get_entries() -> List[Dict[str, Any]]:
    """获取知识库条目（首次调用时自动加载）。"""
    return _load_faq()


@tool
def search_knowledge_base(query: str) -> List[Dict[str, Any]]:
    """在知识库中搜索相关信息。

    使用关键词匹配来查找相关的 FAQ 条目。
    后续阶段将升级为 ChromaDB 向量检索。

    Args:
        query: 搜索查询词（例如"支付方式"、"配送时间"）

    Returns:
        匹配的知识库条目列表，包含内容、来源和相关度评分。
    """
    logger.info(f"[Tool] search_knowledge_base: query={query}")

    entries = _get_entries()
    query_lower = query.lower()
    results: List[Dict[str, Any]] = []

    for entry in entries:
        title_lower = entry["title"].lower()
        content_lower = entry["content"].lower()
        section_lower = entry["section"].lower()

        # 关键词匹配评分
        score = 0.0
        query_words = query_lower.split()
        for word in query_words:
            if word in title_lower:
                score += 0.4
            if word in content_lower:
                score += 0.1
            if word in section_lower:
                score += 0.2

        if score > 0:
            results.append({
                "id": entry["id"],
                "content": entry["content"],
                "title": entry["title"],
                "section": entry["section"],
                "score": min(score, 1.0),
            })

    # 按相关度评分降序排列
    results.sort(key=lambda x: x["score"], reverse=True)

    if not results:
        logger.info(f"[Tool] 未找到查询结果: {query}")
    else:
        logger.info(f"[Tool] 找到 {len(results)} 条结果: {query}")

    return results[:3]  # 返回前 3 条结果


@tool
def retrieve_document(doc_id: str) -> Dict[str, Any]:
    """根据文档 ID 从知识库中获取指定文档。

    Args:
        doc_id: 文档 ID（例如 faq_001）

    Returns:
        文档的完整内容。
    """
    logger.info(f"[Tool] retrieve_document: doc_id={doc_id}")

    for entry in _get_entries():
        if entry["id"] == doc_id:
            return {"success": True, "document": entry}

    return {"success": False, "error": f"Document {doc_id} not found"}


# 导出工具列表
knowledge_tools = [search_knowledge_base, retrieve_document]
