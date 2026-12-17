# 知脉 · 专注问答与 Multi-Agent 工作台

这是一个独立的 React + Vite + TypeScript + Tailwind CSS 客户端。默认使用 **离线演示（Mock）**，首次打开会生成三条本地示例会话。无需模型、密钥或 GPU。界面与示例用于开发验收，不是医疗器械，也不能用于分诊、诊断或治疗决策。

## 本地启动

Node.js 20.19+（20.x）或 22.12+，建议使用 Node.js 24。使用支持 Web Crypto、AbortSignal.any 和原生 dialog 的现代浏览器。在仓库根目录执行：

```bash
cd frontend
npm install
npm run dev
```

打开终端输出的地址（通常为 http://127.0.0.1:5173/ ）。也可使用 `npm ci` 按锁文件安装。

## 用户版（默认入口）

- `/` 为白底问答。默认打开“妈妈的复诊准备”示例，示例使用有限的本地预设，不是真实推理。点击输入框左侧图片按钮可上传化验单/药盒/血压计照片（离线模式内置 3 组跨模态冲突与危急值演示场景），触发图文不一致提醒并支持自动预填到“就诊卡”。点击“整理成就诊卡”打开右侧抽屉，手机上是底部面板；就诊卡会按回答类型或图像解析结果生成准备清单并支持一键复制文本，勾选、写备注并保存后可从侧栏的“收藏与就诊卡”重新打开、修改或删除。
- 顶部书签收藏当前对话，回答下的书签只收藏该轮。Ctrl/⌘ + K 搜索对话或打开操作（输入“工作台”可直达 `/workbench`）。小屏左上角打开侧栏、右上角新建对话，点击中间“知脉”打开当前对话选项。
- 开发时访问 `/?phone=1` 可在电脑上通过同源 iframe 预览手机窄屏布局。此视图独立存储，仅供预览，不能替代真机测试。
- 从“个人设置”切换至在线问答并查看实时连接与 RAG 状态，也可从底部入口跳转 `/workbench`。在线模式仅发送当前问题、匿名用户和会话标识；示例、工程工作台与在线会话分别保存在当前浏览器。就诊卡不是服务端长期记忆：只关联当前回答，不自动发送称呼、清单或备注，不跨设备同步。
- **隐私提醒**：本地数据以明文存储，不要在共享设备上输入敏感资料。删除会话会移除相关收藏、卡片和本地对话，不删除服务端记录。切换模式或关闭页面只终止客户端等待。正式部署应独立隔离工程入口，并为 SPA 路由配置回退到 index.html。

## 工程工作台（`/workbench`）

在终端输出的地址后追加 `/workbench` 打开原有三栏工作台。以下说明针对工作台。

- 点击左栏的测试场景直接发送预设问题。离线回答及其流水线均为模拟，未匹配的问题会返回演示提示。顶部的“模拟在线”和 RAG 状态不代表实际服务状态。
- 点击回复正文或“观测”查看该轮信息。点击引用角标展开参考资料；点击追问立即发起下一轮。Enter 发送，Shift + Enter 换行，支持中文输入法。
- 左下角可编辑匿名用户 ID。每个新会话有独立的随机 session_id；已有记录时切换用户会另开会话。小屏从顶部两侧打开会话和观测面板，按 Esc 关闭。
- 切换模式时会停止等待在途请求，历史回答保留原来的 Mock / Live 标记。不会将 Mock 对话作为上下文重新上传。浏览器停止等待不等于取消已进入后端的计算。
- **隐私**：会话、用户 ID、问题和回答以明文存在当前浏览器该来源的 localStorage；不输入真实患者资料。删除会话只清除当前浏览器的相应记录，不删除后端数据。共享设备请清除本站数据。不要在前端写入模型密钥。

## 联调实时后端

在另一个终端回到**仓库根目录**，按照[项目说明](../README.md)准备 Python 环境及 OpenAI 兼容的模型端点。以下为 PowerShell 示例，端点和模型名需与实际部署一致：

```powershell
python -m pip install -r requirements.txt
$env:MODEL_BASE_URL = "http://127.0.0.1:8000/v1"
$env:MODEL_NAME = "glm4-med-30000"
$env:APP_PORT = "8080"
# 如需本地 ICD-10 查询：
$env:ICD10_DATA_PATH = "./data/icd10/icd10_cn_subset.csv"
python -m app
```

先检查 `http://127.0.0.1:8080/health` 与 `http://127.0.0.1:8080/ready`，再将页面顶部切到 **实时后端（Live）**。Live 立即探测并每 30 秒刷新一次，也可手动刷新。/health 返回 status=ok 表示进程在线；/ready 的 ready 与 rag_initialized 分别表示服务就绪和检索初始化。后端在线不代表模型端点可用，缺少语料、索引或模型时可能出现未就绪或兜底回答。

Vite dev / preview 把同源的 `/v1`、`/health`、`/ready` 转发到 `http://127.0.0.1:8080`，不需要修改 CORS。独立部署 dist 时也要在前置服务器配置相同的反向代理，不能直接双击 HTML 文件。

### 公共契约

```http
POST /v1/chat
Content-Type: application/json

{"message":"什么是高血压？","user_id":"demo_user","session_id":"session-1"}
```

三个字段均为去除首尾空白后的非空字符串，长度上限依次为 8000、128、128 个 Unicode 码点。界面状态、历史、模式和追踪信息不进入请求体。

- 成功读取 `request_id, answer, route, risk_level, disclaimer, follow_up_questions`。未识别的路由仍保留原值。
- 失败读取 `{request_id, error: {code, message}}`，区分 422、503 SERVICE_BUSY / SERVICE_NOT_READY 与 504 REQUEST_TIMEOUT。请求可手动重试，不自动重放。
- 耗时为前端实际经过时间，含网络和解析；Mock 包含本地模拟延迟。ICD-10 候选码和去重的数字引用来自回答文本，并非额外诊断字段。引用不代表内容已经核实。
- **接口不提供 trace**。Live 的六层流水线只表示处理结构，不推断未返回的实际执行结果；Mock 用预设状态演示急诊短路、单域直达与跨域并行。Markdown 禁止原始 HTML、外部图片和非 HTTP(S) 链接。

## 验收

```bash
npm test
npm run build
npm run preview
```

build 先运行 TypeScript 严格检查，再由 Vite 生成 dist。Vitest 使用模拟网络和 React 静态渲染，不依赖 Python 服务。

| 预设场景 | Mock 验收结果 |
| --- | --- |
| 急诊红旗 / 递进词对抗 | emergency 警示条，首层拦截，其余步骤跳过 |
| 否定词放行 | 症状采集，无急诊拦截 |
| 单域科普 | medical_qa、单域直达、可展开引用 |
| 用药边界 | medication_info、用药安全提醒 |
| 跨域多 Agent | 风险分诊、I10、两条引用和模拟多域并行 |

演示内容参考：[世界卫生组织高血压资料](https://www.who.int/zh/news-room/fact-sheets/detail/hypertension)、[WHO ICD-10](https://icd.who.int/browse10/2019/en#/I10)、[北京市卫健委胸痛急救科普](https://wjw.beijing.gov.cn/bmfw_20143/jkzs/jzjj/202211/t20221102_2850165.html)。
