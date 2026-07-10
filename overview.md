# uv 依赖管理迁移完成

## 迁移结果

项目已从 `pip + venv + requirements.txt` 成功迁移到 `uv + pyproject.toml + uv.lock`。

### 新增文件
- **`pyproject.toml`** — 项目元数据 + 依赖定义（主依赖 16 个 + dev 依赖 2 个 + 可选依赖 vector-db 1 个）
- **`uv.lock`** — 精确锁定 145 个包（3788 行）
- **`.venv/`** — uv 管理的虚拟环境（Python 3.13.12）

### 修改文件
- **`.gitignore`** — 添加 `.venv/`

### 关键决策
- **chromadb 移到可选依赖**：`chroma-hnswlib==0.7.6` 没有 Python 3.13 预编译 wheel，且代码中未实际使用 chromadb（知识库用关键词匹配）。移到 `[project.optional-dependencies] vector-db`
- **保留 requirements.txt** 作为兼容备份
- **不改动 Dockerfile 和 README**

### 验证结果
- uv sync：145 包解析，102 包安装，**2.63 秒**完成
- **28 个测试全部通过**

## 日常使用

```bash
# 安装依赖（其他人 clone 项目后）
uv sync

# 安装开发依赖
uv sync --extra dev

# 额外安装 chromadb（后续需要时）
uv sync --extra vector-db

# 添加新依赖
uv add <package>

# 添加开发依赖
uv add --dev <package>

# 运行测试
uv run python -m pytest tests/ -v

# 启动 API 服务
uv run uvicorn src.main:app --reload

# 启动 Streamlit UI
uv run streamlit run src/ui/app.py

# 运行 CLI 演示
uv run python scripts/run_demo.py

# 更新依赖到最新版本
uv lock --upgrade
```

## 注意事项
- `uv run pytest` 在 Windows 上可能被应用控制策略阻止，请用 `uv run python -m pytest` 代替
- `requirements.txt` 已保留作为备份，可安全删除
