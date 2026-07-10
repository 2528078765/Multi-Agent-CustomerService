# 多智能体客服系统

基于 **LangChain + LangGraph** 构建的多智能体客服系统，支持智能路由、工具调用、人机交互（HITL）、图片识别和纯国产大模型驱动的会话管理。

## 简介

本系统模拟了一个完整的电商客服场景，通过 4 个协作智能体完成从意图分析到最终回复的全流程处理。用户可以通过 CLI 命令行或 Streamlit Web 界面与系统交互。当系统检测到投诉或用户要求转人工时，会弹出选择面板让用户决定由真人客服处理还是由 AI 模拟的人工客服"小慧"接管——小慧拥有完整的工单工具链，可以实际查询订单、处理退款、创建工单。

### 核心特性

- **多智能体协作**：Supervisor（主管）→ Knowledge Base（知识库）/ Ticket Agent（工单）/ Human Review（人工审核）
- **结构化输出**：Supervisor 意图分析和 QA 质量评估使用 Pydantic 模型 `with_structured_output()`，无需手动解析 JSON
- **人机交互（HITL）**：使用 LangGraph `interrupt()` 实现暂停/恢复，支持"转人工客服"和"转智能客服（小慧）"两种选择
- **小慧 AI 人工客服**：拥有完整工具调用能力（查订单、退款、建工单、查知识库），支持多轮对话记忆，选择后持续接管
- **图片上传与识别**：Web 端支持图片上传，使用千问 `qwen-vl-plus` 视觉模型分析图片
- **纯国产大模型**：默认使用 DeepSeek，支持通义千问、智谱 GLM-4、文心一言
- **Streamlit Web 界面 + CLI 命令行**：两种交互方式

## 系统架构

```text
START -> Supervisor（意图分析 + 条件路由）
           |-> Knowledge Base Agent（RAG 问答）-> QA Agent -> END
           |-> Ticket Agent（工具调用）-> QA Agent -> END
           |-> Human Review（interrupt/HITL 人工审核）-> END
           |-> END（低置信度时请求澄清）
```

### 智能体角色

| 智能体 | 职责 | 核心特性 |
|--------|------|----------|
| **Supervisor（主管）** | 中央路由器 | 意图分析（结构化输出）、Command API 路由、置信度阈值 |
| **Knowledge Base（知识库）** | RAG 问答专家 | 关键词检索、上下文感知回复、搜索失败时 LLM 兜底 |
| **Ticket Agent（工单）** | 操作处理器 | 多轮工具调用（查订单→退款→确认），Pydantic Schema |
| **QA Agent（质量审核）** | 质量审核员 | 结构化输出评估、低置信度时智能路由 |
| **Human Review（小慧）** | AI 模拟人工客服 | 工单工具 + 知识库工具、多轮对话记忆、防止重复操作 |

### HITL 人机交互流程

```text
触发人工审核（投诉/转人工/低质量响应）
    → 选择面板：① 转人工客服  ② 转智能客服（小慧）
        → 选①：检查真人是否在线
            → 在线：等待真人操作（批准/修改/直接回复）
            → 不在线：提示"无人在线"，可转②
        → 选②：小慧 AI 接管，使用工具处理后续所有消息
```

### LangGraph 特性展示

- **工具调用 (Tool Calling)**：`@tool` 装饰器 + Pydantic Schema，用于订单/退款/工单操作
- **记忆管理 (Memory)**：`MemorySaver`（短期记忆）+ `InMemoryStore`（长期记忆）
- **状态图 (StateGraph)**：5 节点图，共享 `CustomerServiceState` 状态
- **条件路由 (Conditional Routing)**：`Command(goto=...)` API 实现基于意图的路由
- **人机交互 (HITL)**：`interrupt()` 实现暂停/恢复，支持人工审核

## 快速开始

### 1. 安装 uv

> 如果已经装过 uv，跳过这一步。

```bash
# 方式一：用 pip 安装
pip install uv

# 方式二：官方安装脚本（推荐）
# macOS / Linux:
curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows PowerShell:
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

安装完成后验证：

```bash
uv --version
```

### 2. 安装项目依赖

```bash
# 进入项目目录
cd project

# 一键安装所有依赖（自动创建 .venv 虚拟环境 + 解析依赖 + 生成 uv.lock）
uv sync --extra dev
```

`uv sync` 做了三件事：
1. 在项目根目录创建 `.venv/` 虚拟环境（Python 3.13）
2. 读取 `pyproject.toml` 中的依赖列表，解析并安装
3. 生成 `uv.lock`，精确锁定所有依赖版本，保证别人 clone 后装出来的环境一模一样

> **提示**：`--extra dev` 会额外安装 pytest 等开发工具。如果只运行项目不跑测试，可以不加。

### 3. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 文件，填入你的 API Key（默认使用 DeepSeek）
```

### 4. 运行 CLI 演示

```bash
uv run python scripts/run_demo.py
```

### 5. 运行 Web 界面

```bash
uv run streamlit run src/ui/app.py
```

### 6. 运行 API 服务

```bash
uv run uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
# API 文档: http://localhost:8000/docs
```

### 常用 uv 命令速查

| 命令 | 说明 |
|------|------|
| `uv sync` | 安装主依赖 |
| `uv sync --extra dev` | 安装主依赖 + 开发工具（pytest 等） |
| `uv sync --extra vector-db` | 额外安装 chromadb 向量数据库 |
| `uv add <包名>` | 添加一个新的运行时依赖 |
| `uv add --dev <包名>` | 添加一个开发依赖 |
| `uv remove <包名>` | 移除依赖 |
| `uv run <命令>` | 在项目虚拟环境中运行命令 |
| `uv lock --upgrade` | 更新依赖到最新兼容版本 |
| `uv tree` | 查看依赖树 |

## 交互示例

### 知识库问答

```text
用户: 你们支持哪些支付方式？
-> Supervisor: 意图=qa, 置信度=0.95 -> 知识库
-> 知识库: 检索 FAQ，找到支付信息
-> QA Agent: 置信度=0.95 -> 通过
-> 回复: "我们支持支付宝、微信支付、银行卡和 PayPal..."
```

### 工单处理（工具调用）

```text
用户: 我要退款订单 ORD-2024-001, 耳机没声音
-> Supervisor: 意图=ticket, 置信度=0.95 -> 工单智能体
-> 工单智能体: 第1轮调用 query_order() -> 第2轮调用 request_refund()
-> QA Agent: 置信度=0.95 -> 通过
-> 回复: "已为您提交退款申请。退款编号: RF-XXXXXXXX。预计 3-5 个工作日到账。"
```

### 投诉 -> 人机交互（HITL）

```text
用户: 你们的产品太差了，我要投诉！
-> Supervisor: 意图=complaint -> Human Review
-> 弹出选择面板:
   ① 转人工客服   ② 转智能客服（小慧）
-> 选择②:
   小慧: "您好，我是人工客服小慧。非常抱歉给您带来不好的体验..."
   用户: "耳机坏了"
   小慧: 调用 query_order() -> "查到您的订单 ORD-2024-001..."
   用户: "退款"
   小慧: 调用 request_refund() -> "退款已提交，编号 RF-XXXXXXXX"
```

## 多模型支持

系统通过 `LLMFactory` 支持运行时模型切换，默认使用 DeepSeek：

| 提供商 | 模型 | 配置方式 | API Key 申请地址 |
|--------|------|----------|------------------|
| 通义千问 | qwen-plus | OpenAI 兼容 API | [bailian.console.aliyun.com](https://bailian.console.aliyun.com/) |
| 智谱 | GLM-4 | `ChatZhipuAI` | [open.bigmodel.cn](https://open.bigmodel.cn/) |
| 文心 | ERNIE-4.0 | OpenAI 兼容 API | [console.bce.baidu.com](https://console.bce.baidu.com/qianfan/) |
| DeepSeek | deepseek-chat | OpenAI 兼容 API | [platform.deepseek.com](https://platform.deepseek.com/api_keys) |

### 视觉识别

图片分析使用千问 `qwen-vl-plus` 模型。在 `.env` 中配置：

```bash
QWEN_API_KEY=sk-your-key
QWEN_VISION_MODEL=qwen-vl-plus
```

### 切换模型

在 `.env` 中修改 `DEFAULT_MODEL_PROVIDER` 即可，无需改代码：

```bash
DEFAULT_MODEL_PROVIDER=qwen  # 或 zhipu / wenxin / deepseek
```

## 项目结构

```text
├── config/              # 配置（设置、提示词）
├── src/
│   ├── graph/           # LangGraph 状态图
│   │   ├── state.py     # 状态定义 (TypedDict)
│   │   ├── graph.py     # 图构建
│   │   ├── nodes/       # 智能体节点（supervisor, kb, ticket, qa, human_review）
│   │   └── tools/       # 工具定义（ticket_tools, knowledge_tools）
│   ├── models/          # LLM 工厂（多模型支持）+ 视觉识别（vision.py）
│   ├── memory/          # 记忆管理器
│   ├── knowledge/       # 知识库管理
│   ├── api/             # FastAPI 路由
│   ├── ui/              # Streamlit Web 界面
│   └── main.py          # FastAPI 入口
├── data/knowledge/      # FAQ 文档
├── scripts/             # 演示和设置脚本
├── tests/               # 单元测试
├── pyproject.toml       # 项目元数据 + 依赖定义（uv 管理）
├── uv.lock              # 依赖版本锁定文件
└── requirements.txt     # 依赖列表（兼容备份）
```

## 技术栈

- **uv** - 包管理与虚拟环境（替代 pip + venv）
- **LangChain** 0.3.15 - LLM 抽象层和工具调用
- **LangGraph** 0.3.4 - StateGraph、Command API、interrupt()
- **FastAPI** 0.115.6 - REST API 服务
- **Streamlit** 1.41.1 - Web 界面
- **Pydantic** 2.10.5 - 数据校验和配置
- **pytest** 8.3.4 - 测试框架

## API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/chat` | 向多智能体系统发送消息 |
| POST | `/api/human-review` | 提交人工审核决策 |
| GET | `/api/health` | 健康检查 |
| GET | `/docs` | Swagger API 文档 |

## 许可证

MIT
