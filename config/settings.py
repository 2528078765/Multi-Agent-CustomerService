"""应用配置，基于 Pydantic Settings。"""

from typing import Optional, Literal
from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    """从环境变量加载的应用配置。"""

    # LLM - Qwen（通义千问）
    qwen_api_key: Optional[str] = None
    qwen_api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_model: str = "qwen-plus"
    qwen_vision_model: str = "qwen-vl-plus"  # 视觉识别专用模型

    # LLM - Zhipu（智谱 AI）
    zhipu_api_key: Optional[str] = None
    zhipu_api_base: str = "https://open.bigmodel.cn/api/paas/v4/"
    zhipu_model: str = "glm-4"

    # LLM - Wenxin（文心一言）
    wenxin_api_key: Optional[str] = None
    wenxin_api_base: str = "https://aip.baidubce.com/rpc/2.0/ai_custom/v1/wenxinworkshop/chat"
    wenxin_model: str = "ernie-4.0-turbo-8k"

    # LLM - DeepSeek（深度求索，OpenAI 兼容 API）
    deepseek_api_key: Optional[str] = None
    deepseek_api_base: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"

    # 默认模型提供商
    default_model_provider: Literal["deepseek", "qwen", "zhipu", "wenxin"] = "deepseek"

    # 人工客服在线状态（true=有真人客服在线, false=AI 顶替人工）
    human_agent_online: bool = False

    # 向量数据库
    chroma_persist_dir: str = str(Path(__file__).parent.parent / "data" / "chroma")

    # LangSmith 链路追踪
    langchain_tracing_v2: bool = False
    langchain_api_key: Optional[str] = None
    langchain_project: str = "customer-service-agent"

    # API 服务器配置
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_debug: bool = True

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
