# 工程基线

## Python 与安装

- **Docker 镜像目标版本为 Python 3.11**（`Dockerfile`：`FROM python:3.11-slim`）。
- **当前 Windows 开发机实测测试版本为 Python 3.13.5**（conda base，pytest 8.3.4），实测结论见 `docs/environment.md`。
- 这两个版本是不同环境的事实，**不代表 3.11 已通过全量测试**：目前没有任何在 3.11 下运行完整测试套件的记录，仓库中也没有对应测试日志。若需对外声明 3.11 兼容，必须先在该版本下实际运行 `scripts/run_tests.py full` 并保存日志。
- 代码语法基线为 3.10+（使用了 `X | None` 与 `match` 之外的现代语法）。不修改系统 Python，也不强制锁定补丁版本。
- 训练环境与 CUDA / PyTorch / LLaMA-Factory 的兼容要求独立管理。
- 在项目根目录创建并激活虚拟环境后安装：

```text
python -m venv .venv
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

`requirements.txt` 是当前 runtime 的直接依赖；`requirements-dev.txt` 引入 runtime 依赖并补充 pytest、PDF 实验报告生成和 FastAPI TestClient 依赖。sentence-transformers 属于可选本地模型路径，不是基础 runtime 依赖。

## 测试

正式测试只在 `tests/`：

```text
python scripts/run_tests.py collect   # 仅收集
python scripts/run_tests.py full      # 完整运行
```

`scripts/run_tests.py` 会自动挑选可用的 Python 解释器（必须能导入运行时分依赖），输出解释器版本与依赖状态，把日志写到 `tmp/test_logs/`，并原样返回 pytest 的退出码。详见 `docs/environment.md`。

`pytest.ini` 将默认发现限制在 `tests/`，并采用 importlib 模式避免归档副本中的同名测试模块污染收集。

## 环境变量

复制 `.env.example` 为本地 `.env`，不要提交 `.env` 或真实密钥。应用不会自动加载 `.env`；运行前需由 shell 或启动器导出变量。FastAPI 设置从进程环境读取，包括 `APP_HOST`、`APP_PORT`、`APP_MAX_CONCURRENCY`、`APP_REQUEST_TIMEOUT_SECONDS`、`APP_LOG_LEVEL`、`MODEL_BASE_URL`、`MODEL_NAME`、`MODEL_API_KEY` 和可选的 `RAG_INDEX_PATH`；可选 Embedding runtime 继续读取 `SEMANTIC_CHUNK_API_KEY`。

应用运行日志使用标准库 `logging` 输出 JSON 事件。日志仅包含请求 ID、HTTP 方法、路由模板、状态、耗时和固定错误码等字段，不记录请求/回答正文、Trace、Memory、RAG chunk、Tool 数据、提示词、密钥或异常原文。日志级别可通过 `APP_LOG_LEVEL` 设置为 `DEBUG`、`INFO`、`WARNING`、`ERROR` 或 `CRITICAL`。

相对项目路径由项目根目录的 `project_paths.py` 基于仓库根解析，避免从不同工作目录启动时 Harness 配置、Harness 创建的 Memory SQLite 和 RAG runtime 路径漂移；绝对路径保持显式路径语义。直接构造 SQLiteMemoryStore 的旧调用方式不变。

## 不提交的运行产物

`.gitignore` 精确排除虚拟环境、pytest 缓存、Memory SQLite、RAG embedding cache / FAISS index、evaluation 运行结果、临时目录和模型资产。医学原始资料、manifest、benchmark 数据集及用户保留的 `output/` 不会因忽略整棵 `data/` 或 `output/` 而被隐藏。

项目已包含最小 FastAPI 服务层与 Docker 部署配置（`Dockerfile`、`docker-compose.yml`、`.dockerignore`），并提供静态一致性测试（`tests/test_docker_config.py`）。**这些只证明配置存在且自洽，没有真实 `docker build` / `docker compose up` 的成功记录**，不能据此声称已部署或已上线。Redis 尚未引入。
