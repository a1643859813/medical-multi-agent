# 部署说明

本项目的容器只运行 FastAPI 与现有 Agent Runtime。vLLM/GLM、预构建 FAISS 索引和其他模型资产由容器外部提供；构建镜像不会下载模型或医学资料，也不会构建 FAISS。

## 本地启动

使用 Python 3.11 并安装运行依赖：

```powershell
python -m pip install -r requirements.txt
$env:APP_HOST = "127.0.0.1"
$env:APP_PORT = "8080"
$env:MODEL_BASE_URL = "http://127.0.0.1:8000/v1"
$env:MODEL_NAME = "glm4-med-30000"
python -m app
```

本地进程直接读取系统环境变量，不会自动解析 `.env`。需要启用本地 RAG 时，将 `RAG_INDEX_PATH` 设置为项目内预构建索引目录或可访问的绝对路径，并按现有 `config/semantic_chunking.json` 要求提供 Embedding 凭据。未配置 `RAG_INDEX_PATH` 时，Runtime 不加载 RAG 索引。

## Docker Compose 启动

1. 复制 `.env.example` 为 `.env`，按部署环境编辑其中的示例值。不要把密钥写入镜像或提交到版本控制。
2. 配置 `MODEL_ENDPOINT` 为容器可访问的 OpenAI-compatible chat endpoint。默认示例为 `http://host.docker.internal:8000/v1`；Compose 在 Linux Docker Engine 中通过 `host-gateway` 提供该主机名。
3. 如需 RAG，将 `RAG_INDEX_PATH` 设为容器内路径 `/app/data/rag/index/embedding_v4_core39_faiss`，并将 `RAG_INDEX_HOST_PATH` 设为宿主机已有的预构建索引目录。索引以只读方式挂载；不要在容器内重建索引。
4. 如启用 RAG，按现有 embedding 配置提供 `SEMANTIC_CHUNK_API_KEY`。

启动和查看服务：

```bash
docker compose --env-file .env up --build -d
docker compose ps
```

停止 API 容器：

```bash
docker compose down
```

Compose 使用 `.env` 为自身变量插值；这不代表 Python 应用会自动加载该文件。应用只接收 Compose 明确传入的进程环境变量。`APP_PORT` 是宿主机发布端口，容器内服务固定监听 `8080`；容器内 `APP_HOST` 固定覆盖为 `0.0.0.0`，以便从容器外访问。

## vLLM 连接

Compose 只启动 `medical-agent-api`，通过 `MODEL_ENDPOINT` 映射到应用现有的 `MODEL_BASE_URL` 配置；`MODEL_NAME` 和可选的 `MODEL_API_KEY` 同样由环境变量传入。vLLM 必须由外部独立管理，不属于本 Compose 项目。

容器内的 `127.0.0.1` 指向容器自身，不是宿主机。若 vLLM 与 Docker 运行在同一主机，需确保 vLLM endpoint 能从容器网络访问。仅绑定宿主机 loopback 的 vLLM 服务通常无法通过 `host.docker.internal` 访问；如需调整监听地址，应同时用主机防火墙限制访问，不要将推理端口直接暴露到不可信网络。远程 vLLM 则将 `MODEL_ENDPOINT` 配为该服务可达的地址。

## RAG 与持久化路径

- 预构建索引挂载到 `/app/data/rag/index/embedding_v4_core39_faiss`，只读。
- Embedding 缓存位于 `/app/data/rag/cache`，由 Compose 命名卷持久化且允许应用用户写入。
- Memory 数据目录 `/app/data/memory` 也由命名卷持久化；当前仓库 Harness 配置默认关闭 Memory。
- `RAG_INDEX_PATH` 为空时不初始化 RAG；非空时必须指向容器内已挂载且包含现有 FAISS 索引文件的目录。

镜像中保留应用代码和 `config/`；`.dockerignore` 排除模型、checkpoint、运行时向量索引、Embedding 缓存、数据库、日志和本地构建产物。部署使用现有 `requirements.txt` 的版本范围，不提供完整的传递依赖锁文件。

## 健康检查

```bash
curl -i http://localhost:${APP_PORT:-8080}/health
curl -i http://localhost:${APP_PORT:-8080}/ready
```

- `/health` 返回 HTTP 层健康响应。
- `/ready` 在应用 Runtime 已初始化、且启用的本地 RAG 索引完成初始化时返回就绪状态。它不请求 vLLM 或 Embedding API，因此不能证明外部 endpoint、凭据或模型生成正常。
- Compose healthcheck 使用 `/ready`。如配置的本地索引不可用，容器会保持非健康状态，日志中也不应包含 API 密钥。
