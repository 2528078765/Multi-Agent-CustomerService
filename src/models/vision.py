"""图片识别模块 — 使用通义千问视觉模型分析图片。

DeepSeek 不支持图片识别，因此图片分析统一使用千问（Qwen）的视觉模型。
"""

import base64
from pathlib import Path
from typing import Optional
from loguru import logger
from config.settings import settings


def encode_image_to_base64(image_path: str) -> Optional[str]:
    """将本地图片文件编码为 base64 字符串。

    Args:
        image_path: 图片文件的本地路径。

    Returns:
        base64 编码的字符串，失败时返回 None。
    """
    try:
        path = Path(image_path)
        if not path.exists():
            logger.error(f"[Vision] 图片文件不存在: {image_path}")
            return None

        with open(path, "rb") as f:
            image_data = f.read()

        encoded = base64.b64encode(image_data).decode("utf-8")
        logger.info(f"[Vision] 图片编码成功: {path.name} ({len(image_data)} 字节)")
        return encoded
    except Exception as e:
        logger.error(f"[Vision] 图片编码失败: {e}")
        return None


def encode_bytes_to_base64(image_bytes: bytes) -> str:
    """将图片字节数据编码为 base64 字符串。

    Args:
        image_bytes: 图片的原始字节数据。

    Returns:
        base64 编码的字符串。
    """
    return base64.b64encode(image_bytes).decode("utf-8")


def analyze_image(image_base64: str, context: str = "") -> str:
    """使用千问视觉模型分析图片内容。

    将图片发送给千问视觉模型，结合上下文（用户问题或客服需求）
    返回对图片的描述和分析。

    Args:
        image_base64: 图片的 base64 编码字符串。
        context: 分析上下文（例如："用户声称耳机坏了，请检查图片中耳机是否有损坏"）。

    Returns:
        千问视觉模型对图片的分析描述文本。
    """
    if not settings.qwen_api_key:
        logger.warning("[Vision] 千问 API Key 未设置，无法分析图片")
        return "[图片分析不可用：未配置千问 API Key]"

    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage
    except ImportError:
        logger.error("[Vision] langchain-openai 未安装")
        return "[图片分析不可用：缺少依赖]"

    # 构建分析提示词
    if context:
        prompt = (
            f"请仔细查看这张图片。背景信息：{context}\n\n"
            "请用中文详细描述图片中看到的内容，特别关注与背景信息相关的细节。"
            "如果图片中有商品，请描述商品的外观、状态；"
            "如果图片中有损坏，请描述损坏的位置和程度。"
        )
    else:
        prompt = "请用中文详细描述这张图片的内容。"

    vision_llm = ChatOpenAI(
        api_key=settings.qwen_api_key,
        base_url=settings.qwen_api_base,
        model=settings.qwen_vision_model,
        temperature=0.1,  # 低温度确保描述准确
        max_tokens=1000,
    )

    # 构造多模态消息（文本 + 图片）
    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{image_base64}"
                },
            },
        ]
    )

    try:
        logger.info(f"[Vision] 正在使用 {settings.qwen_vision_model} 分析图片...")
        response = vision_llm.invoke([message])
        analysis = response.content.strip()
        logger.info(f"[Vision] 图片分析完成: {analysis[:100]}...")
        return analysis
    except Exception as e:
        logger.error(f"[Vision] 图片分析失败: {e}")
        return f"[图片分析失败: {e}]"


def analyze_image_with_question(image_base64: str, question: str) -> str:
    """结合具体问题分析图片。

    用于客服场景中，用户上传图片后，客服需要针对图片提出具体问题。

    Args:
        image_base64: 图片的 base64 编码字符串。
        question: 针对图片的具体问题（例如："图片中的耳机线是否断了？"）。

    Returns:
        千问视觉模型对问题的回答。
    """
    if not settings.qwen_api_key:
        return "[图片分析不可用]"

    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage
    except ImportError:
        return "[图片分析不可用：缺少依赖]"

    vision_llm = ChatOpenAI(
        api_key=settings.qwen_api_key,
        base_url=settings.qwen_api_base,
        model=settings.qwen_vision_model,
        temperature=0.1,
        max_tokens=1000,
    )

    message = HumanMessage(
        content=[
            {"type": "text", "text": question},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{image_base64}"
                },
            },
        ]
    )

    try:
        logger.info(f"[Vision] 针对图片提问: {question[:80]}...")
        response = vision_llm.invoke([message])
        return response.content.strip()
    except Exception as e:
        logger.error(f"[Vision] 图片问答失败: {e}")
        return f"[图片分析失败: {e}]"
