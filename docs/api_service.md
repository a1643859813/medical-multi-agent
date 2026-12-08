# 本地 Agent HTTP 服务

此服务是就业工程实践中的 HTTP 适配层，不是临床产品。HTTP 层只校验输入、分配请求 ID、限制并发并调用既有 `MedicalAgentOrchestrator.handle()`；Safety、Router、Skill、Supervisor、RAG、Memory 与 OutputGuard 仍由原运行时负责。

## 启动

推荐 Python 3.11。安装项目依赖后，在项目根目录通过环境变量配置并启动：

```bash
python -m pip install -r requirements.txt
python -m app
```

`APP_HOST` / `APP_PORT` 设置监听地址。也可直接运行 `python -m uvicorn app.main:app --host 127.0.0.1 --port 8080` 并显式指定地址。`.env.example` 是手工复制/填写的参考；程序不自动读取 `.env`。默认模型端点为 `http://127.0.0.1:8000/v1`、模型名为 `glm4-med-30000`。默认只监听本机回环地址，也没有用户认证；不要把服务直接暴露到公网。

## 配置

- `APP_HOST`、`APP_PORT`：服务监听地址，默认 `127.0.0.1:8080`。
- `APP_MAX_CONCURRENCY`：已接纳的同步 Agent 请求上限，默认 `2`，允许范围 `1..32`。
- `APP_REQUEST_TIMEOUT_SECONDS`：HTTP 等待上限，默认 `45` 秒，允许范围 `0.1..600`。
- `MODEL_BASE_URL`、`MODEL_NAME`、`MODEL_API_KEY`：现有 OpenAI 兼容模型客户端的配置；API Key 可留空。
- `RAG_INDEX_PATH`：可选的本地持久化 RAG 索引目录；相对路径以项目根目录为基准。设置后应用使用 `config/semantic_chunking.json` 中已有的 embedding 配置与 RAG 工厂校验/加载索引，但就绪探针不会提交 embedding 请求。
- `SEMANTIC_CHUNK_API_KEY`：仅在实际查询需要现有远程 embedding 客户端时使用。它不会被 API 返回或写入 Trace。
- Harness / Memory 仍由 `config/agent_harness.yaml` 管理；HTTP 服务不覆盖其业务配置。

## HTTP 接口

### `GET /health`

只报告进程存活：`{"status":"ok"}`。它不构建或探测模型、Embedding、RAG。

### `GET /ready`

应用运行时完成装配后返回 `ready=true` 与 `rag_initialized` 布尔值。未就绪时返回安全错误 envelope。它不调用模型或 Embedding API，也不暴露配置路径、错误详情或密钥。

### `POST /v1/chat`

请求只接受三个字符串字段；额外字段一律以 422 拒绝：

```json
{
  "message": "什么是高血压？",
  "user_id": "user-1",
  "session_id": "session-1"
}
```

字符串会去除首尾空白；`message` 最长 8000 字符，两个 ID 各最长 128 字符。调用方不能指定 route、risk、tools、agents、system prompt 或 Memory 内容。每次请求生成一个服务端 request ID，通过 `X-Request-ID`、响应体及 Orchestrator Trace 关联。

成功响应仅包含显式白名单字段，不序列化完整 Agent 对象：

```json
{
  "request_id": "...",
  "answer": "...",
  "route": "medical_qa",
  "risk_level": "unknown",
  "disclaimer": "...",
  "follow_up_questions": []
}
```

Trace、Memory 正文、RAG chunk、Tool 参数/原始结果、Supervisor 计划、Agent 中间答案、Prompt 和 Secret 均不在 API 响应中。安全规则产生的固定回答属于正常业务响应，仍返回 200。

错误使用 `{request_id, error: {code, message}}`，不会携带异常文本或 traceback。常见代码包括 `VALIDATION_ERROR`、`SERVICE_NOT_READY`、`REQUEST_TIMEOUT`、`MODEL_UNAVAILABLE`、`SERVICE_BUSY` 与 `INTERNAL_ERROR`。

## 同步 Agent 与 HTTP 超时

HTTP handler 是异步函数，但核心 Agent 仍是同步调用，通过 AnyIO 有界 worker limiter 执行。服务并发满时立即返回 `SERVICE_BUSY`，不积累无限请求队列。

请求超时表示 HTTP 调用方停止等待，不表示 Python 可以强制杀死已经开始运行的线程。超时后的同步任务可能继续运行到现有 Agent/模型 deadline 返回；其 worker 和服务并发名额会一直占用到实际结束，避免超时后偷偷扩大并行度。底层任务仍依赖现有模型、工具和 Supervisor deadline 收尾。

短期会话仍由现有 `InMemorySessionStore` 管理；其重启行为没有因 HTTP 接入而改变。API 测试通过 Fake/Stub Orchestrator 完成，不访问真实模型、Embedding 或外网。
