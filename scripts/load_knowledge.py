"""将知识库文档加载到 ChromaDB 向量数据库的脚本。

当前阶段，知识库使用简单的关键词匹配。
后续阶段，此脚本会将文档加载到 ChromaDB 进行向量检索。

用法: python scripts/load_knowledge.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
from loguru import logger


def load_knowledge_base():
    """将 FAQ 文档加载到向量数据库。

    当前使用 knowledge_tools.py 中的模拟知识库。
    后续阶段将使用 ChromaDB 进行向量检索。
    """
    logger.info("[Knowledge] 正在加载知识库...")

    faq_path = Path(__file__).parent.parent / "data" / "knowledge" / "faq.md"

    if faq_path.exists():
        content = faq_path.read_text(encoding="utf-8")
        logger.info(f"[Knowledge] 已从 {faq_path} 加载 FAQ（{len(content)} 字符）")

        # 解析章节（后续阶段：将使用文本分割器）
        sections = []
        current_section = []
        for line in content.split("\n"):
            if line.startswith("### "):
                if current_section:
                    sections.append("\n".join(current_section))
                current_section = [line]
            else:
                current_section.append(line)
        if current_section:
            sections.append("\n".join(current_section))

        logger.info(f"[Knowledge] 解析出 {len(sections)} 个 FAQ 章节")
        return sections
    else:
        logger.warning(f"[Knowledge] 未找到 FAQ 文件: {faq_path}")
        return []


if __name__ == "__main__":
    sections = load_knowledge_base()
    print(f"\n已加载 {len(sections)} 个知识库章节:")
    for i, section in enumerate(sections):
        title = section.split("\n")[0].replace("### ", "")
        print(f"  {i+1}. {title}")
