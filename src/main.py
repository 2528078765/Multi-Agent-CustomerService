"""FastAPI 主入口 - 提供客服 API 服务。

运行命令: uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from src.api.routes.chat import router as chat_router

app = FastAPI(
    title="多智能体客服系统",
    description="""
    基于 LangChain + LangGraph 构建的多智能体客服系统。

    ## 功能特性
    - **多智能体协作**: Supervisor + 知识库 + 工单 + QA 四大智能体
    - **工具调用 (Tool Calling)**: 订单查询、退款申请、工单创建
    - **记忆管理**: 短期记忆（对话历史）+ 长期记忆（用户画像）
    - **状态图 (StateGraph)**: LangGraph StateGraph + Command API 路由
    - **条件路由**: 基于意图和置信度的条件路由
    - **人机交互 (HITL)**: interrupt() 实现低置信度响应的人工审核
    """,
    version="1.0.0",
)

# CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(chat_router)


@app.on_event("startup")
async def startup_event():
    logger.info("[Server] 客服 API 服务正在启动...")


@app.get("/")
async def root():
    return {
        "service": "多智能体客服系统",
        "docs": "/docs",
        "health": "/api/health",
    }


if __name__ == "__main__":
    import uvicorn
    from config.settings import settings

    uvicorn.run(
        "src.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_debug,
    )
