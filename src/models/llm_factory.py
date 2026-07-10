"""LLM 工厂 - 多模型提供商的统一接口。

通过 LangChain 的 ChatOpenAI 抽象层和各提供商的专属集成，
支持 OpenAI、通义千问、智谱、文心、DeepSeek 等模型的运行时切换。
"""

from typing import Optional, Literal, Dict, Any
from loguru import logger
from config.settings import settings

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None

ModelProvider = Literal["deepseek", "qwen", "zhipu", "wenxin"]

# 各智能体的模型配置：不同智能体可使用不同模型
# provider 设为 None 则使用 settings.default_model_provider（默认 deepseek）
AGENT_MODEL_CONFIG: Dict[str, Dict[str, Any]] = {
    "supervisor": {"provider": None, "temperature": 0.3},
    "knowledge_base": {"provider": None, "temperature": 0.7},
    "ticket_agent": {"provider": None, "temperature": 0.1},
    "qa_agent": {"provider": None, "temperature": 0.3},
}


def create_llm(
    provider: Optional[ModelProvider] = None,
    temperature: float = 0.7,
    **kwargs,
):
    """为指定提供商创建 LangChain ChatModel 实例。

    Args:
        provider: 模型提供商名称。默认使用 settings.default_model_provider。
        temperature: 采样温度。值越低输出越确定。
        **kwargs: 传递给模型构造函数的其他参数。

    Returns:
        LangChain ChatModel 实例。

    Raises:
        ValueError: 提供商不受支持时抛出。
        ImportError: 缺少必要依赖包时抛出。
    """
    if ChatOpenAI is None:
        raise ImportError(
            "需要安装 langchain-openai。安装命令: pip install langchain-openai"
        )

    provider = provider or settings.default_model_provider
    logger.info(f"Creating LLM with provider={provider}, temperature={temperature}")

    if provider == "qwen":
        # 通义千问使用 OpenAI 兼容 API
        if not settings.qwen_api_key:
            logger.warning("通义千问 API Key 未设置，回退到 DeepSeek")
            return create_llm("deepseek", temperature, **kwargs)
        return ChatOpenAI(
            api_key=settings.qwen_api_key,
            base_url=settings.qwen_api_base,
            model=settings.qwen_model,
            temperature=temperature,
            **kwargs,
        )

    elif provider == "zhipu":
        # 智谱有专属的 LangChain 集成
        try:
            from langchain_community.chat_models import ChatZhipuAI
            return ChatZhipuAI(
                api_key=settings.zhipu_api_key,
                model=settings.zhipu_model,
                temperature=temperature,
                **kwargs,
            )
        except ImportError:
            logger.warning(
                "ChatZhipuAI 不可用，尝试使用 OpenAI 兼容端点"
            )
            return ChatOpenAI(
                api_key=settings.zhipu_api_key,
                base_url=settings.zhipu_api_base,
                model=settings.zhipu_model,
                temperature=temperature,
                **kwargs,
            )

    elif provider == "wenxin":
        # 文心使用 OpenAI 兼容 API
        if not settings.wenxin_api_key:
            logger.warning("文心 API Key 未设置，回退到 DeepSeek")
            return create_llm("deepseek", temperature, **kwargs)
        return ChatOpenAI(
            api_key=settings.wenxin_api_key,
            base_url=settings.wenxin_api_base,
            model=settings.wenxin_model,
            temperature=temperature,
            **kwargs,
        )

    elif provider == "deepseek":
        # DeepSeek 使用 OpenAI 兼容 API
        if not settings.deepseek_api_key:
            logger.warning("DeepSeek API Key 未设置，回退到通义千问")
            return create_llm("qwen", temperature, **kwargs)
        return ChatOpenAI(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_api_base,
            model=settings.deepseek_model,
            temperature=temperature,
            **kwargs,
        )

    else:
        raise ValueError(f"不支持的模型提供商: {provider}")


def get_llm_for_agent(agent_name: str):
    """为指定智能体获取预配置的 LLM。

    每个智能体可以在 AGENT_MODEL_CONFIG 中配置不同的模型提供商和温度参数。

    Args:
        agent_name: 智能体名称（supervisor、knowledge_base、ticket_agent、qa_agent）。

    Returns:
        为该智能体配置好的 LangChain ChatModel。
    """
    config = AGENT_MODEL_CONFIG.get(
        agent_name, {"provider": settings.default_model_provider, "temperature": 0.7}
    )
    return create_llm(**config)
