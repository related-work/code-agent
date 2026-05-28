# Code Agent

基于 LangGraph 的本地代码编辑 Agent，在 CLI 中通过自然语言完成代码读取、创建与修改，接入 OpenAI 兼容模型与 MCP Tool 扩展外部能力。

## 架构概览

```
                        ┌──────────────────────────────┐
                        │      前端 Web UI (Vue 3)     │
                        │   App.vue / ChatPanel.vue     │
                        │   SessionSidebar.vue          │
                        └──────────────┬───────────────┘
                                       │ HTTP + SSE
                                       ▼
┌─────────────────────────────────────────────────────────────┐
│                    Web API 层 (api/)                         │
│  FastAPI + uvicorn  端口 8001                                │
│  routes/chat.py    POST /send → GET /stream (SSE)           │
│  routes/session.py  创建 / 列表 / 删除 / 切换                 │
│  routes/system.py   健康检查 / 配置信息                       │
│  schemas.py         Pydantic 数据模型                        │
│  deps.py            AppContext 依赖注入                       │
└──────────────┬──────────────────────────────────────────────┘
               │                      ┌──────────────────────┐
               │                      │    CLI (main.py)     │
               │                      │  交互循环 / 命令处理   │
               │                      └──────────┬───────────┘
               │                                 │
┌──────────────▼─────────────────────────────────▼────────────┐
│                  LangGraph 状态图 (graph.py)                  │
│                                                              │
│  START → llm_call → confirm_node → tool_node → post_tool   │
│               │          │                       │          │
│               │          └── (拒绝) → llm_call   │          │
│               │                                  │          │
│               └── verify_node ← post_tool(有修改) │          │
│                       │                           │          │
│                       └── tool_node → llm_call    │          │
│                                                              │
│               └── END (无工具调用 / 达上限 / 死循环)          │
└──────────────┬──────────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────────────┐
│                    工具层 (tools.py)                          │
│  代码探索: list_files / read_file / search_text / search_files│
│  代码编辑: write_file / replace_in_file / batch_edit          │
│  命令执行: run_command                                         │
│  任务规划: write_todos / update_todo                           │
│  技能管理: activate_skill / deactivate_skill / list_skills     │
└──────────────┬──────────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────────────┐
│                   基础设施层                                   │
│  context.py   上下文管理 / 摄入截断 + 三层压缩 / 再水化          │
│  config.py    .env 配置加载与校验                              │
│  model.py     OpenAI 兼容模型接入                              │
│  safety.py    命令安全策略 (危险拦截 + 确认提示)                │
│  sandbox.py   bwrap 沙箱 + systemd cgroup 资源限制             │
│  skills.py    技能管理 + Agent 自主激活工具 (内置 + MD 外部)    │
│  tool_provider.py  工具提供者抽象 (Local / MCP)               │
│  logging_config.py 结构化日志                                 │
└──────────────┬──────────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────────────┐
│                   存储层 (store.py)                            │
│                                                              │
│  AbstractStore ─── 统一接口 (会话/消息/事件/待办 CRUD)          │
│       │                                                      │
│       ├── FileStore  —— JSON 文件存储 (CLI 默认)              │
│       │    .code-agent/sessions/{session_id}.json            │
│       │                                                      │
│       └── SqlStore   —— SQLite 异步存储 (Web API 默认)        │
│            .code-agent/agent.db                              │
│            tables: sessions / messages / events / todo_items │
│            首次启动自动迁移旧 JSON 数据                        │
└─────────────────────────────────────────────────────────────┘
```

## 核心功能

### 1. LangGraph 状态编排

基于 LangGraph 构建六节点执行链路，节点间通过条件边流转：

|       节点        | 职责 |
|------------------|------------------|
| `llm_call`       | 调用 LLM：上下文压缩 → 插入待办列表 → 模型推理 → 死循环检测 → 步数限制 |
| `confirm_node`   | 审批工具调用，支持三种模式（见下） |
| `tool_node`      | 执行工具并返回结果（handle_tool_errors=True，异常不中断流程） |
| `post_tool_node` | 后处理：摄入截断工具结果 → 检测文件修改路径 → 同步待办状态 |
| `verify_node`    | 对修改文件执行自动验证：回读 + 语法检查（python-edit skill 使用 `python -m py_compile`） |

**`confirm_node` 三种审批模式**（通过 `APPROVAL_MODE` 环境变量控制）：

| 模式 | 行为 | 适用场景 |
|------|------|----------|
| `never` | 所有工具调用直接放行，不询问用户 | 完全信任的沙箱环境 |
| `file` | 仅对文件编辑工具（write_file / replace_in_file / edit_file / batch_edit）和危险命令确认，安全命令自动放行 | 日常开发，平衡安全与效率 |
| `task`（默认） | 每轮对话首次写操作弹出确认，确认后本轮内所有后续工具调用自动放行 | 交互式编码，避免频繁打断 |

三种模式均不影响只读 Skill 的写拦截（`Skill.readonly=True` 时硬拒绝写操作，不可绕过）。

**AgentState** 字段：

```
messages: Annotated[list[AnyMessage], operator.add]  # 累积追加
llm_calls: Annotated[int, operator.add]               # LLM 调用计数
token_usage: Annotated[int, operator.add]             # Token 消耗计数
step_count: int                                        # 当前步数（每轮重置）
pending_verification: bool                             # 是否有待验证的文件修改
pending_verification_paths: list[str]                  # 待验证文件路径
todo_list: list[dict]                                  # 待办列表状态
confirm_approved: bool                                 # task 模式下本轮已确认
```

**流转条件**：
- `should_continue`：有工具调用 → confirm_node；有待验证 → verify_node；否则 → END
- `should_continue_after_confirm`：确认通过 → tool_node；拒绝 → llm_call
- `should_continue_after_verify`：有验证工具调用 → tool_node；否则 → llm_call

**终止条件**：
- LLM 无工具调用（任务完成）
- 达到最大步数限制（`MAX_STEPS = 30`）
- 检测到死循环（连续 `MAX_REPEATED_CALLS = 3` 次相同工具调用）

### 2. 上下文压缩机制

#### 2.1 触发时机与整体流程

上下文压缩有三个触发条件，满足任一即触发：

| 触发条件 | 说明 | 行为 |
|----------|------|------|
| **Token 超预算** | 估算 token 超过 `max_context_tokens × 0.80` | LLM 增量摘要压缩 |
| **消息数超阈值** | 消息数超过 `max(100, max_context_tokens // 400)` | 强制 LLM 压缩（防止 microcompact 掩盖真实 token 压力） |
| **手动触发** | 用户输入 `/compact` 命令 | 以 `force=True` 模式压缩，触发前自动归档完整历史 |

自动触发的完整流程：

```
call_model() 被调用
  │
  ├─ 1. 构建消息列表: [SystemMessage, ...state.messages]
  │
  ├─ 2. 第 0 层: microcompact_messages() — 旧 ToolMessage → 磁盘缓存（每次必执行）
  │
  ├─ 3. token 超预算 或 消息数超阈值?
  │     ├─ Yes + compact_model 可用 → compact_messages()
  │     │         │
  │     │         ├─ 分离已有摘要消息 vs 普通消息
  │     │         ├─ 保留最近 COMPACT_KEEP_RECENT(6) 条
  │     │         ├─ 普通旧消息 → LLM 结构化摘要（10 节）
  │     │         ├─ 旧摘要超预算? → 元摘要合并（单摘要 ≥50% 也会自压缩）
  │     │         ├─ 提取已编辑/已读文件路径
  │     │         └─ 构造再水化消息
  │     │
  │     ├─ Yes + 无 compact_model → trim_messages()
  │     └─ No → 直接使用当前消息
  │
  ├─ 4. 压缩后注入 Todo 列表（SystemMessage 插入第 2 位，不污染图状态）
  │
  ├─ 5. 送入模型。token 超限? → 预算降至 75%，trim_messages 重试（最多 2 次）
  │    重试时会识别 httpx/requests 超时 + 讯飞 Engine Busy 等临时错误
  │
  └─ 6. 压缩前后消息数减少? → 归档原始消息 + 发射 RemoveMessage 清理图状态
```

**摄入时截断**（每次工具执行后，独立于压缩流程）：

```
tool_node 返回 ToolMessage(完整结果)
  │
  └─ post_tool_node → _ingest_tool_messages()
       │
       ├─ 验证消息 (auto_verify_*): 压缩为简短摘要（同第 2 层）
       └─ 普通工具结果: ingest_tool_result()
            │
            ├─ 小结果 (< 130 行且 < 8000 字符): 原样保留
            └─ 大结果: 保留前 100 行 + 后 20 行, 完整内容缓存到磁盘
                 └─ 上下文只保留: "[工具结果已截断] ... 头尾行 ... [完整输出缓存: .code-agent/cache/...]"
```

#### 2.2 压缩策略详解

上下文控制在两个阶段独立运作：

- **摄入时（每次工具执行后）**：基于规则的截断，不调用 LLM，对应 Claude Code 的运行时截断
- **压缩时（LLM 调用前）**：三层 LLM 压缩 + 硬裁剪兜底

---

**第 0 层（摄入截断）：ingest_tool_result** — [context.py:408-462](src/code_agent/context.py)

核心设计：在工具结果写入对话历史**之前**就将其截断。这是与 Claude Code 对齐的关键机制。

触发时机：每次 `tool_node` 执行后 → `post_tool_node` → `_ingest_tool_messages()`。

策略（纯规则，不调 LLM）：
- 内容 ≤ 130 行且 ≤ 8000 字符：原样保留
- 超过阈值：保留前 100 行 + 后 20 行，省略中间部分
- 完整内容写入 `.code-agent/cache/tool-results/{name}_{id}.txt`
- 上下文格式：`[工具结果已截断] tool_name 输出共 N 行 / M 字符，显示前 100 行和后 20 行: ... [完整输出缓存: .code-agent/cache/...]`

同时处理验证消息（`auto_verify_*`）：
- `read_file`：保留前 5 行 + "共 N 行，已省略 M 行"
- `run_command`：保留 exit_code + 输出摘要

效果估算：一个 10000 行的 `read_file` 结果从 ~200K tokens → ~2400 tokens（头 100 行 + 尾 20 行），节省 ~99%。

此外，在压缩阶段的 `_format_messages_for_compact` 中，工具调用的**参数**（如 `write_file` 的 content）也会被截断到 `MAX_TOOL_ARG_CHARS`（300 字符），防止工具调用请求本身撑爆压缩模型的上下文。

---

**第 1 层：Microcompact（微压缩）** — [context.py:676-772](src/code_agent/context.py)

作为第二层防御，对**更早期**的 ToolMessage 进一步归档到磁盘。每次 `call_model` 必执行。

- 扫描消息列表，识别内容超过 `MICROCOMPACT_TOOL_RESULT_THRESHOLD`（1000 字符）的 `ToolMessage`
- 跳过最近 `MICROCOMPACT_KEEP_RECENT`（8）条，保持最新工具结果完整
- 将符合条件的内容写入 `.code-agent/cache/tool-results/{tool_name}_{hash}.txt`
- 上下文中的消息替换为：`[工具结果已缓存] name (tool_call_id: xxx)\n缓存路径: ...`
- 如果存根比原始内容更长（内容本身就很短），跳过不处理

注意：由于摄入截断（第 0 层）已将大型结果缩小到 ~120 行，微压缩主要处理的是累计效应（大量中等大小的旧结果）。

---

**第 2 层：LLM 增量摘要（核心）** — [context.py:775-950](src/code_agent/context.py)

将早期对话压缩为结构化摘要，保留工作状态而非原始对话内容。

流程：
1. 分离已有摘要消息（以 `[上下文压缩摘要 #` 开头的 SystemMessage）和普通消息
2. 保留最近 `COMPACT_KEEP_RECENT`（6）条消息不变
3. 将更早的普通消息格式化为纯文本，发送给 LLM 生成摘要
4. 摘要编号递增：`[上下文压缩摘要 #1]`、`[上下文压缩摘要 #2]` ...
5. 摘要注入到消息列表开头（SystemPrompt 之后），作为"已压缩的历史上下文"

如果早期消息过多（超过摘要模型的输入限制），自动拆分为多批分别摘要，最后合并。

LLM 被要求生成 10 个标准化部分：

| 部分 | 内容 |
|------|------|
| `## Technical Context` | 项目语言、框架、关键依赖 |
| `## Project Overview` | 项目结构和模块组织 |
| `## Files Examined` | **每个已读/已修改文件的路径、读写类型、关键发现。防止压缩后重复读取** |
| `## Code Changes` | 已修改文件及具体改动。只读文件标注 "Read-only analysis" |
| `## Debugging & Issues` | 遇到的错误（含精确错误消息）、调试过程和解决方案 |
| `## Current Status` | 当前任务进展，具体到哪个步骤已完成 |
| `## Pending Tasks` | 待完成的任务清单（**必须逐字复制 write_todos 的 todo 列表**） |
| `## User Preferences` | 用户表达的风格偏好和约束 |
| `## Key Decisions` | 重要设计决策及其原因 |
| `## Next Step` | 基于最近用户意图的最合理下一步 |

**第 2.5 层：元摘要合并** — [context.py:153-199](src/code_agent/context.py)

当旧摘要总 token 超过压缩预算的 `COMPACT_META_SUMMARY_RATIO`（50%）时触发合并：

- 多个摘要（≥2）：发送给 LLM 合并为单一元摘要
- 单个摘要超预算：自压缩（让 LLM 精简自身冗余）
- 合并后标签：`[上下文压缩摘要 #1-3 合并]`

---

**第 3 层：硬裁剪回退（Trim）** — [context.py:1010-1105](src/code_agent/context.py)

当所有上层压缩失败或仍超预算时的最终兜底：

- `budget = min(max_tokens × (1 - safety_ratio), max_tokens × 0.96)` — 软预算与硬上限双重保护
- 始终保留第一条 SystemMessage（超预算时截断内容，不丢弃对话）
- 从末尾向前遍历消息，逐条加入直到填满预算
- 被裁剪的早期消息替换为 `[上下文裁剪] 已省略 N 条`
- **兜底保证**：即使所有消息都超预算，强制保留最后一条，防止返回空对话列表导致 API 报 "Invalid messages"
- `force=True` 时（手动 `/compact`），目标设为预算的 50%

此外，`call_model()` 内置 **token 超限自动重试**：当 API 返回 token 超限或临时错误（讯飞 Engine Busy、httpx ReadTimeout 等）时，自动将预算降至 75%，重新裁剪后重试（最多 2 次）。

#### 2.3 再水化（Rehydration）

LLM 摘要压缩后，Agent 的短期工作上下文可能丢失。再水化通过追加消息恢复关键上下文：

1. **SystemMessage**：指导 Agent 先阅读摘要，然后列出：
   - 最近编辑的文件路径（从 `write_file`/`edit_file` 工具调用提取）
   - 最近读取的文件路径（从 `read_file` 工具调用提取），并指示"除非摘要信息不足，否则无需重新读取"
   - 活跃 skill（如有），提示可调用 `activate_skill()` 恢复
2. **HumanMessage**：指示 Agent 继续之前的工作，不要重新询问用户需求

**边界情况处理**：即使没有编辑/读取任何文件且没有活跃 skill，也会生成基础续接消息，确保 Agent 不会在压缩后完全丢失方向。

#### 2.4 Token 估算

系统不依赖 API 返回的精确 token 数（并非所有 OpenAI 兼容 API 都返回），使用 `RoughTokenEstimator` 做字符级粗估：

- 英文字符/代码：3 字符 ≈ 1 token（`CHARS_PER_TOKEN_EN = 3.0`）— 相比常见的 4.0 更保守，为代码（实际约 2.5-3.0）留有安全余量
- 中日韩字符：1.2 字符 ≈ 1 token（`CHARS_PER_TOKEN_CJK = 1.2`）
- 每条消息额外计入 `MSG_OVERHEAD_TOKENS = 4` 作为格式开销
- 自动检测 Unicode 范围，混合文本分别计算

保守估算确保分批和截断逻辑不会因低估而超出 API 限制。

`call_model()` 优先从 `usage_metadata` 或 `response_metadata` 提取 API 返回的精确值，取不到时回退到字符估算。

#### 2.5 配置参数

核心参数定义在 [context.py](src/code_agent/context.py) 和 [graph.py](src/code_agent/graph.py)：

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `DEFAULT_MAX_CONTEXT_TOKENS` | 97,280 | 上下文窗口总大小（`LLM_MAX_CONTEXT_TOKENS` 环境变量） |
| `DEFAULT_SAFETY_RATIO` | 0.20 | 为模型输出预留的 token 比例（`LLM_CONTEXT_SAFETY_RATIO` 环境变量，范围 0.05-0.50） |
| `COMPACT_KEEP_RECENT` | 6 | LLM 压缩时保持完整不变的最近消息数 |
| `COMPACT_REHYDRATE_MAX_FILES` | 5 | 再水化消息中引用的最大文件路径数（编辑+读取分别计算） |
| `MICROCOMPACT_KEEP_RECENT` | 8 | 微压缩中保持完整的最近 ToolMessage 数 |
| `MICROCOMPACT_TOOL_RESULT_THRESHOLD` | 1000 | ToolMessage 内容超过此字符数时触发微压缩 |
| `COMPACT_META_SUMMARY_RATIO` | 0.50 | 旧摘要总 token 超过压缩预算的此比例时触发元摘要合并 |
| `COMPACT_MODEL_INPUT_RESERVE` | 1000 | 压缩模型输入中为系统提示和开销保留的 token 缓冲 |
| `CHARS_PER_TOKEN_EN` | 3.0 | 英文字符 per token 估算因子（代码保守值） |
| `CHARS_PER_TOKEN_CJK` | 1.2 | 中日韩字符 per token 估算因子 |
| `INGEST_HEAD_LINES` | 100 | 摄入截断时保留的头行数 |
| `INGEST_TAIL_LINES` | 20 | 摄入截断时保留的尾行数 |
| `MSG_OVERHEAD_TOKENS` | 4 | 每条消息的格式开销估算 |
| `MAX_TOOL_ARG_CHARS` | 300 | 压缩时工具调用参数的最大字符数 |
| `COMPACT_MSG_COUNT_THRESHOLD` | `max(100, ctx//400)` | 消息数超过此值强制压缩（`graph.py`，动态计算） |
| `_DEFAULT_MAX_OUTPUT_RATIO` | 0.20 | `max_tokens` 占比（`LLM_MAX_OUTPUT_TOKENS` 环境变量可覆盖，`model.py`） |
| `INGEST_MAX_CHARS` | 50000 | 摄入截断的字符阈值，低于此值不截断 |
| `MAX_TOOL_ARG_CHARS` | 300 | 压缩阶段工具调用参数截断阈值 |

#### 2.6 DeepSeek V3.2 特殊处理

DeepSeek V3.2 存在内部推理（thinking）阶段，该阶段消耗 completion token 预算但对客户端不可见（讯飞星辰 API 不流式输出 `reasoning_content`）。在无 `max_tokens` 限制时，大上下文下推理可能消耗全部输出预算导致内容截断（`finish_reason="length"`），或推理时间过长导致 HTTP 超时（`ReadTimeout`）。

**对策：**
- `model.py` 中默认设置 `max_tokens = max_context_tokens × 0.20 = 19456`，确保可见输出有足够空间
- 可通过 `LLM_MAX_OUTPUT_TOKENS` 环境变量覆盖
- `_is_retryable_error` 识别 `httpx.ReadTimeout` 和讯飞 `Engine Busy` 等临时错误，触发自动降级重试

#### 2.7 Todo 持久化与会话清理

**Todo 列表持久化：**
- Todo 列表在 `call_model` 压缩**之后**、模型调用**之前**注入（作为临时 SystemMessage，不污染图状态）
- 每次 `save_session` 将当前 todo 列表同步写入会话 JSON 文件
- 启动时自动从会话文件恢复 todo 列表到 `TodoStore`

**Reset 时自动清理：**
- `/reset` 命令会清空会话文件 + 归档目录 + `.code-agent/cache/tool-results/` 工具缓存
- `TodoStore` 同时被清空

#### 2.8 手动触发与归档

用户输入 `/compact` 时，系统以 `force=True` 模式执行压缩（目标为预算的 50%），并在**覆盖会话文件前自动将完整历史归档**到 `.code-agent/sessions/{session_id}.archives/{timestamp}.json`。这意味着压缩后的摘要替换了工作会话中的详细历史，但原始对话完整保留在归档文件中，可通过 `/archives` 和 `/archive <n>` 命令随时回溯。

### 3. 工具体系

**代码探索**：
- `list_files` — 列出目录内容，支持递归、深度限制和结果上限
- `read_file` — 按行范围读取文件
- `search_text` — 基于 ripgrep 搜索文件内容
- `search_files` — 基于 glob 模式搜索文件名

**代码编辑**：
- `write_file` — 创建或覆盖文件
- `replace_in_file` — 按文本片段精确替换
- `batch_edit` — 批量编辑多个位置

**命令执行**：
- `run_command` — 在工作区根目录执行 shell 命令，含安全策略拦截

**任务规划**：
- `write_todos` — 为复杂多步任务写入待办列表
- `update_todo` — 更新待办状态（pending / in_progress / done）

**技能管理**：
- `list_available_skills` — 列出所有可用 skill 及用途
- `activate_skill` — 激活指定 skill，Agent 根据任务自主调用
- `deactivate_skill` — 停用当前 skill，恢复通用模式

### 4. 安全策略与沙箱

**命令安全策略**（[safety.py](src/code_agent/safety.py)）：

安全策略分两级——**危险拦截**（硬拒绝）和**确认提示**（需用户同意）：

| 级别 | 操作示例 | 行为 |
|------|----------|------|
| 危险拦截 | `rm -rf`、`sudo`、`mkfs`、`dd to /dev`、远程下载执行、kill -9、shutdown、fork 炸弹 | 直接拒绝，不可绕过 |
| 确认提示 | `rm`（非递归）、`git push`、`git reset --hard`、`chmod`、`chown` | 向用户展示命令详情，确认后放行 |

安全命令（如 `ls`、`cat`、`python` 等）自动放行，无需确认。`repo-review` 等只读 Skill 自动拒绝所有写操作。

**沙箱机制**（[sandbox.py](src/code_agent/sandbox.py)）：

基于 `bwrap`（Bubblewrap）实现轻量级命令隔离，不使用 Docker：

| 维度 | 能力 | 实现 |
|------|------|------|
| 文件系统 | 根文件系统只读挂载，工作区可写 | `bwrap --ro-bind / / --bind <workspace> <workspace>` |
| 网络 | 支持 `restricted`（默认）和 `none` 模式 | `bwrap --unshare-net` |
| 权限 | 丢弃所有 Linux capabilities | `bwrap --cap-drop ALL` |
| 进程 | 新建独立会话，父进程退出时自动终止 | `bwrap --new-session --die-with-parent` |
| 额外挂载 | 支持按需添加只读/读写路径 | `--ro-bind` / `--bind` 按路径:ro/rw 配置 |

**资源限制**：通过 `systemd-run --user --scope` 施加 cgroup 约束（systemd-run 不可用时静默跳过）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MemoryMax` | 1G | 内存上限 |
| `CPUQuota` | 50% | CPU 配额 |
| `TasksMax` | 100 | 最大进程数 |

开启沙箱后 `run_command` 工具的命令会经过 `systemd-run` → `bwrap` → `bash -c` 三层包装执行。当环境为**容器内嵌套**或 **bwrap 不可用**时，自动跳过沙箱并输出警告。

**配置方式**：通过环境变量控制：

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `SANDBOX_ENABLED` | `1` | 是否启用沙箱 |
| `SANDBOX_NETWORK` | `restricted` | 网络模式：`restricted` / `none` |
| `SANDBOX_MEMORY` | `1G` | 内存限制 |
| `SANDBOX_CPU_QUOTA` | `50%` | CPU 配额 |
| `SANDBOX_MAX_PROCS` | `100` | 最大进程数 |
| `SANDBOX_EXTRA_BINDS` | (空) | 额外挂载路径，格式：`/path1:ro,/path2:rw` |

### 5. 会话持久化与历史归档

**存储后端**：通过 `store.py` 抽象层提供双后端支持：

| 后端 | 类 | 存储位置 | 使用场景 |
|------|-----|---------|---------|
| JSON 文件 | `FileStore` | `.code-agent/sessions/{session_id}.json` | CLI 模式 |
| SQLite | `SqlStore` | `.code-agent/agent.db` | Web API 模式 |

**SQLite 数据库表结构**：

| 表名 | 作用 | 关键字段 |
|------|------|---------|
| `sessions` | 会话元信息 | id, workspace, created_at, updated_at, active_skill |
| `messages` | 聊天消息 | session_id, role(human/ai/tool/system), content, tool_calls_json, seq |
| `events` | 工具调用事件 | session_id, kind(tool_call/tool_result), name, args_json, content_summary |
| `todo_items` | 待办列表 | session_id, todo_id, desc, status(pending/in_progress/done) |

- 外键 `ON DELETE CASCADE`：删除会话时自动清理所有关联消息/事件/待办
- WAL 模式：支持并发读写，不互相阻塞
- **首次启动自动迁移**：`.code-agent/sessions/*.json` 中的旧数据自动导入 SQLite，已迁移的不会重复导入
- 可通过 `AppContext(store=FileStore(...))` 切换回 JSON 文件存储

**历史归档机制**：

手动 `/compact` 压缩上下文前，系统自动将**完整历史归档**到 `.code-agent/sessions/{session_id}.archives/{timestamp}.json`，避免对话细节永久丢失。归档文件与工作会话文件独立存储，可随时回溯。

归档管理命令：

| 命令 | 功能 |
|------|------|
| `/archives` | 列出所有归档，显示序号、时间、压缩原因、消息数量 |
| `/archive <序号\|文件名>` | 查看指定归档的完整对话内容 |

### 6. 技能系统（Skill）

#### 6.1 设计目标

Skill 是将编码最佳实践编码为可复用策略的机制。每个 Skill 封装了一个特定任务领域的指导原则，通过注入系统提示影响 LLM 的行为模式。核心设计原则：

- **Agent 自主感知**：可用 skill 列表始终出现在系统提示中，LLM 无需用户告知即可发现并选择
- **工具化激活**：LLM 通过调用 `activate_skill` / `deactivate_skill` 工具自主切换，而非依赖用户手动命令
- **可变容器模式**：`SkillManager` 是工具和主循环之间的共享可变桥梁，工具写，主循环读
- **延迟生效**：Agent 在轮次 N 调用激活工具 → 轮次结束后 main loop 重建 Graph → 轮次 N+1 新 skill prompt 生效

#### 6.2 Skill 数据结构

```python
@dataclass(frozen=True, slots=True)
class Skill:
    name: str                      # 唯一标识，如 "python-edit"
    description: str               # 用途简述，显示在系统提示的 skill 列表中
    prompt_fragment: str           # 注入系统提示的策略文本
    verify_command: str | None     # 可选验证命令模板，{paths} 替换为修改文件列表
    readonly: bool                 # 只读标记，True 时 confirm_node 拒绝所有写操作
```

#### 6.3 SkillManager：可变桥梁

`SkillManager` 是连接三个独立组件的中枢：

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  skill 工具      │     │   SkillManager    │     │  main loop       │
│  (LLM 调用)      │────>│                    │────>│  (每轮结束检查)   │
│                  │     │  active: str|None  │     │                  │
│  manager.activate│     │  changed: bool     │     │  consume_changed()│
│  manager.deact.  │     │                    │     │  → 重建 Graph    │
└─────────────────┘     └──────────────────┘     └─────────────────┘
```

| 方法 | 调用者 | 作用 |
|------|--------|------|
| `activate(name) -> str` | skill 工具 / `/skill` 命令 | 设置 `active`，标记 `changed=True`，返回结果消息 |
| `deactivate() -> str` | skill 工具 / `/skill none` | 清空 `active`，标记 `changed=True` |
| `list_available() -> str` | `list_available_skills` 工具 | 返回格式化 skill 列表（含 active 标记） |
| `get_active() -> Skill \| None` | `build_runtime_graph` | 读取当前 Skill 对象用于构建 Graph |
| `consume_changed() -> bool` | main loop 每轮结束后 | 读取并复位 `changed`，True 时触发 Graph 重建 |

#### 6.4 三种激活路径

| 路径 | 入口 | 生效时机 | 实现 |
|------|------|----------|------|
| **Agent 自主激活** | LLM 调用 `activate_skill("python-edit")` 工具 | 下一轮（当前轮工具返回确认，下一轮 Graph 含新 prompt） | `_make_activate_skill_tool` → `manager.activate()` → `changed=True` → main loop 在轮次结束后 `consume_changed()` → `graph_builder()` |
| **用户手动命令** | `/skill python-edit` | 立即（命令处理后立即重建 Graph） | `_handle_skill_command` → `manager.activate()` → `consume_changed()` → `graph_builder()` |
| **CLI 启动参数** | `--skill python-edit` | 启动时（构建初始 Graph 前） | `SkillManager(initial=cli_skill)` → `graph_builder()` 读取 |

#### 6.5 Graph 重建流程

```
agent turn 结束
  │
  ├─ skill_manager.consume_changed()
  │     │
  │     ├─ True → graph = graph_builder()
  │     │           │
  │     │           ├─ skill_manager.get_active() → Skill | None
  │     │           ├─ Skill.prompt_fragment → 注入 SystemPrompt
  │     │           ├─ Skill.readonly → confirm_node 拦截写操作
  │     │           └─ Skill.verify_command → verify_node 构造验证命令
  │     │
  │     └─ False → 继续使用当前 Graph
  │
  └─ 下一轮用户输入使用最新 Graph
```

#### 6.6 内置 Skill

**python-edit**：Python 文件编辑策略
- 强制先读后写、最小化修改、保持代码风格
- 禁止不经阅读直接写入、禁止引入无关改动、禁止擅自添加第三方依赖
- 验证命令：`python -m py_compile {paths}`

**repo-review**：仓库审查策略（只读）
- 识别入口点、模块边界、风险和缺失的验证
- 提供具体、有优先级的建议
- `readonly=True`：confirm_node 自动拒绝所有写操作

#### 6.7 外部 Skill 格式

外部 skill 从 `.code-agent/skills/` 和 `~/.config/code-agent/skills/` 目录自动加载，外部可覆盖同名内置 skill。文件格式为 Markdown + YAML frontmatter：

```markdown
---
name: rust-edit
description: 适合 Rust 项目修改，强调 cargo check 和 clippy 验证
verify_command: cargo check
readonly: false
---

# Rust Edit

When editing Rust files:

1. **Read first** — Use `read_file` to inspect the target module.
2. **Smallest change** — Prefer `replace_in_file` for targeted edits.
3. **Verify** — Run `cargo check` after edits; run `cargo clippy` before completion.
```

加载优先级：项目本地 `.code-agent/skills/` > 全局 `~/.config/code-agent/skills/` > 内置 `SKILLS` 字典。同名字段外部覆盖内置。

### 7. 工具后端

- **Local**：直接暴露 Python 工具实现，完整功能
- **MCP**：通过 `langchain-mcp-adapters` 接入 MCP filesystem server，保留本地命令执行工具

### 8. Web API

基于 FastAPI 的 HTTP + SSE 接口，提供与 CLI 相同的 Agent 能力。

**启动**：

```bash
python -m uvicorn code_agent.api.app:app --host 0.0.0.0 --port 8001 --reload
```

**接口一览**：

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/system/health` | 健康检查，返回 `{"status": "ok"}` |
| GET | `/api/system/config` | 返回脱敏后的当前服务配置 |
| POST | `/api/session/create` | 创建新会话，返回 `session_id` |
| GET | `/api/session/list` | 列出所有会话，按更新时间倒序 |
| POST | `/api/session/delete` | 删除会话（CASCADE 自动清理） |
| POST | `/api/session/switch` | 预热指定会话的后端资源 |
| GET | `/api/session/current` | 获取指定会话详情 |
| POST | `/api/session/skill` | 激活/关闭会话的 skill |
| POST | `/api/chat/send` | 提交消息，返回 SSE 流地址 |
| GET | `/api/chat/stream` | SSE 流式接收 token/tool_call/tool_result/done |
| GET | `/api/chat/history` | 拉取完整历史消息 |
| POST | `/api/chat/stop` | 中断正在执行的 agent |

**Swagger 文档**：启动后访问 `http://0.0.0.0:8001/docs` 可交互式调试所有接口。

**前端开发服务器**：

```bash
cd web && npm run dev
```

Vite 自动将 `/api/*` 请求代理到 `http://127.0.0.1:8001`（见 `web/vite.config.ts`）。

**流式通信流程**：

```
POST /api/chat/send      → 暂存消息 → 返回 stream_url
GET  /api/chat/stream     → 建立 SSE → 后台 Agent 执行
  → token: "我"           → 逐字推送
  → tool_call: read_file  → 工具调用通知
  → tool_result: ...      → 工具结果
  → done: {llm_calls: 2}  → 完成
```

## 工作流状态

```
AgentState:
  messages: list[AnyMessage]       # 对话消息（累积追加）
  llm_calls: int                   # LLM 调用计数
  token_usage: int                 # Token 消耗计数
  step_count: int                  # 当前步数（每轮重置）
  pending_verification: bool       # 是否有待验证的文件修改
  pending_verification_paths: list # 待验证文件路径列表
  todo_list: list[dict]            # 待办列表状态
```

流转条件：
- `should_continue`：有工具调用 → confirm_node；有待验证 → verify_node；否则 → END
- `should_continue_after_confirm`：确认通过 → tool_node；拒绝 → llm_call
- `should_continue_after_verify`：有验证工具调用 → tool_node；否则 → llm_call

终止条件：
- LLM 无工具调用（任务完成）
- 达到最大步数限制
- 检测到死循环（连续重复工具调用）

## 项目结构

```
src/code_agent/
├── main.py            # CLI 入口、交互循环、命令处理
├── graph.py           # LangGraph 状态图构建与节点实现
├── context.py         # 上下文管理、摄入截断 + 三层压缩策略、Token 估算
├── tools.py           # 工具定义、TodoStore、TodoPrinter
├── tool_provider.py   # 工具提供者抽象（Local / MCP）
├── config.py          # .env 配置加载与校验
├── model.py           # OpenAI 兼容模型接入
├── safety.py          # 命令安全策略（危险拦截 + 确认提示）
├── sandbox.py         # bwrap 沙箱 + systemd cgroup 资源限制
├── session_store.py   # 会话持久化 + 历史归档
├── store.py           # 存储抽象层（AbstractStore / FileStore / SqlStore）
├── skills.py          # 技能扫描与激活
├── memory.py          # Agent 跨会话记忆
├── diff_view.py       # Git diff 可视化
├── git_tools.py       # Git 操作工具
├── lint_runner.py     # 代码 Lint 运行器
├── test_runner.py     # 测试运行器
├── logging_config.py  # 结构化日志配置
├── __init__.py
├── __main__.py
└── api/               # Web API 层
    ├── app.py         # FastAPI 应用入口 + CORS + 生命周期
    ├── deps.py        # AppContext 依赖注入
    ├── schemas.py     # Pydantic 请求/响应数据模型
    └── routes/
        ├── chat.py    # 聊天接口（发送 / SSE 流式 / 历史 / 停止）
        ├── session.py # 会话管理接口
        └── system.py  # 系统接口（健康检查 / 配置）

web/                   # 前端（Vue 3 + TypeScript + Vite）
├── src/
│   ├── App.vue        # 根组件
│   ├── main.ts        # 前端入口
│   ├── style.css      # 全局样式
│   ├── components/
│   │   ├── ChatPanel.vue      # 聊天面板
│   │   ├── MessageBubble.vue  # 消息气泡
│   │   ├── ToolCallCard.vue   # 工具调用卡片
│   │   └── SessionSidebar.vue # 会话侧边栏
│   ├── composables/
│   │   ├── useChat.ts    # 聊天逻辑（发送 / SSE 接收 / 历史加载）
│   │   └── useSession.ts # 会话逻辑（创建 / 列表 / 切换 / 删除）
│   └── types/
│       └── index.ts      # 类型定义 + API_BASE
├── vite.config.ts        # Vite 构建配置（含 /api 代理到 8001）
└── package.json

tests/
├── test_context.py       # 上下文压缩与摘要测试
├── test_tools.py         # 工具与待办测试
├── test_safety.py        # 安全策略测试
├── test_sandbox.py       # 沙箱机制测试
├── test_config.py        # 配置加载测试
├── test_session_store.py # 会话持久化与归档测试
├── test_main.py          # CLI 交互与命令处理测试
├── test_graph.py         # 状态图流转测试
├── test_skills.py        # 技能加载测试
├── test_tool_provider.py # 工具提供者测试
├── test_memory.py        # 记忆系统测试
├── test_git_tools.py     # Git 工具测试
├── test_lint_runner.py   # Lint 运行器测试
├── test_test_runner.py   # 测试运行器测试
└── test_diff_view.py     # Diff 视图测试
```

## 学生管理系统

本项目包含一个完整的学生管理系统示例，位于 `src/student_manager/` 目录下。这是一个简单但功能完整的学生信息管理系统，采用模块化架构设计。

### 功能特性

1. **学生数据管理**
   - 学生信息增删改查
   - 成绩管理（各科目成绩录入、更新、删除）
   - 学生信息搜索（按姓名、班级、ID）
   
2. **数据持久化**
   - JSON文件存储学生数据
   - 自动备份机制
   - 数据完整性校验

3. **统计功能**
   - 学生总数统计
   - 班级分布统计
   - 成绩统计分析
   - 性别分布统计

4. **用户界面**
   - 交互式命令行界面
   - 清晰的菜单导航
   - 输入验证和错误处理

### 项目结构

```
src/student_manager/
├── __init__.py          # 包初始化
├── __main__.py          # 主程序入口
├── models/              # 数据模型层
│   ├── __init__.py
│   └── student.py       # Student 数据类
├── core/                # 核心业务逻辑层
│   ├── __init__.py
│   └── manager.py       # StudentManager 核心管理器
├── data/                # 数据持久化层
│   ├── __init__.py
│   └── storage.py       # StudentStorage 存储类
└── cli/                 # 用户界面层
    ├── __init__.py
    └── cli.py           # StudentCLI 命令行界面
```

### 快速开始

#### 方式一：模块方式运行
```bash
# 进入项目根目录
cd /path/to/code-agent

# 运行学生管理系统
python -m student_manager
```

#### 方式二：直接运行CLI
```bash
# 进入项目根目录
cd /path/to/code-agent

# 直接运行CLI
python -c "from src.student_manager.cli import main; main()"
```

### 使用示例

启动程序后，您将看到以下主菜单：

```
============================================================
                    学生管理系统 - 主菜单                      
============================================================
1. 显示所有学生
2. 添加新学生
3. 查找学生
4. 更新学生信息
5. 删除学生
6. 学生成绩管理
7. 统计信息
0. 退出系统
============================================================
```

#### 添加学生
选择菜单项 2，按照提示输入学生信息：
- 姓名（必填）
- 年龄（必填，18-100）
- 班级（必填）
- 性别（必填，男/女）
- 联系电话（可选）
- 邮箱（可选）
- 地址（可选）

#### 管理成绩
选择菜单项 6，然后选择：
1. 查看学生成绩
2. 添加/更新成绩
3. 删除成绩

需要先输入学生ID，然后按提示操作。

#### 统计信息
选择菜单项 7，可以查看：
1. 学生总数统计（总人数、男女比例、年龄分布）
2. 班级统计（各班级人数）
3. 成绩统计（各科目最高分、最低分、平均分）

### 技术特点

1. **模块化设计**
   - 清晰的四层架构：模型层、核心层、数据层、界面层
   - 各模块职责单一，易于维护和扩展

2. **数据验证**
   - 输入数据格式验证
   - 年龄范围限制（18-100）
   - 性别有效性检查（男/女）
   - 成绩范围检查（0-100）

3. **错误处理**
   - 友好的错误提示信息
   - 异常情况下的数据保护
   - 用户操作确认机制

4. **数据安全**
   - 数据保存时自动创建备份文件
   - 文件操作错误处理
   - 数据完整性校验

### 数据存储

学生数据默认保存在 `students.json` 文件中，格式如下：

```json
[
  {
    "id": "550e8400-e29b-41d4-a716-446655440000",
    "student_id": "20230001",
    "name": "张三",
    "age": 18,
    "grade": "大一",
    "gender": "男",
    "major": "计算机科学",
    "email": "zhangsan@example.com",
    "phone": "13800138000",
    "address": "北京市朝阳区",
    "scores": {
      "数学": 90,
      "语文": 85
    },
    "gpa": 0.0,
    "total_credits": 0,
    "status": "在校",
    "remarks": "",
    "created_at": "2024-01-01T10:00:00",
    "updated_at": "2024-01-01T10:00:00"
  }
]
```

### 扩展建议

1. **功能扩展**
   - 添加课程管理功能
   - 实现教师信息管理
   - 添加成绩报表导出

2. **技术改进**
   - 使用数据库替换JSON文件存储
   - 添加Web界面
   - 实现RESTful API

3. **部署优化**
   - 添加Docker支持
   - 实现配置化管理
   - 添加日志系统

### 运行

```bash
# 检查配置
PYTHONPATH=src python -m code_agent --check-config

# 交互式对话
PYTHONPATH=src python -m code_agent --workspace /path/to/project

# 指定 .env 文件
PYTHONPATH=src python -m code_agent --env /path/to/.env --workspace /path/to/project
```

交互命令：
- `/compact` — 手动压缩上下文（自动归档完整历史）
- `/archives` — 列出所有压缩归档
- `/archive <序号|文件名>` — 查看指定归档内容
- `/reset` — 重置当前会话
- `/skill <name>` — 切换技能
- `/session <id>` — 切换会话
- `/help` — 显示帮助
- `/exit` / `/quit` — 退出

## 配置参考

### 环境变量

所有配置通过环境变量或 `.env` 文件设置，`.env` 查找顺序：

1. `--env` 命令行参数指定的路径
2. 当前工作目录下的 `.env`
3. `~/.config/code-agent/.env`

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `LLM_MODEL_ID` | (必填) | 模型 ID，如 `deepseek-chat` |
| `LLM_API_KEY` | (必填) | API 密钥 |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | API 端点地址 |
| `LLM_MAX_CONTEXT_TOKENS` | `97280` | 上下文窗口大小（token 数） |
| `LLM_CONTEXT_SAFETY_RATIO` | `0.20` | 为模型输出预留的 token 比例，范围 0.05-0.50 |
| `LLM_TIMEOUT` | `600` | 单次 API 调用超时（秒） |
| `LLM_TEMPERATURE` | `0` | 模型温度参数 |
| `TOOL_BACKEND` | `local` | 工具后端：`local` 或 `mcp` |
| `APPROVAL_MODE` | `task` | 审批模式：`never`（全放行）、`file`（仅确认文件编辑）、`task`（每轮一次） |
| `SANDBOX_ENABLED` | `1` | 是否启用 bwrap 沙箱 |
| `SANDBOX_NETWORK` | `restricted` | 沙箱网络模式：`restricted` / `none` |
| `SANDBOX_MEMORY` | `1G` | 沙箱内存上限 |
| `SANDBOX_CPU_QUOTA` | `50%` | 沙箱 CPU 配额 |
| `SANDBOX_MAX_PROCS` | `100` | 沙箱最大进程数 |
| `SANDBOX_EXTRA_BINDS` | (空) | 额外挂载路径，如 `/host/path:ro,/data:rw` |
| `LOG_TO_FILE` | `false` | 是否启用文件日志 |
| `LOG_VERBOSE` | `false` | 是否启用 DEBUG 级别日志 |
| `MCP_SERVER_NAME` | `filesystem` | MCP 服务名称 |
| `MCP_FILESYSTEM_COMMAND` | `npx` | MCP filesystem server 启动命令 |
| `MCP_FILESYSTEM_PACKAGE` | `@modelcontextprotocol/server-filesystem` | MCP filesystem server 包名 |

### AgentConfig 结构

```python
@dataclass(frozen=True, slots=True)
class AgentConfig:
    llm_model_id: str
    llm_api_key: str
    llm_base_url: str
    llm_max_context_tokens: int
    llm_timeout: int
    llm_temperature: float
    tool_backend: str              # "local" | "mcp"
    sandbox_enabled: bool
    sandbox_network: str
    sandbox_memory: str
    sandbox_cpu_quota: str
    sandbox_max_procs: int
    sandbox_extra_binds: str
    approval_mode: str             # "never" | "file" | "task"
    log_to_file: bool
    log_verbose: bool
    mcp_server_name: str
    mcp_filesystem_command: str
    mcp_filesystem_package: str
    loaded_from: Path | None       # .env 文件来源
```

## 单轮执行完整流程

以用户输入 "帮我在 app.py 加一个健康检查接口" 为例：

```
 1. main loop 读取用户输入
 2. graph.astream({messages: [..., HumanMessage("帮我在 app.py...")], ...})
 3. 
 4. [llm_call 节点]
 5.   ├─ 构建消息: [SystemPrompt, TodoList, ...history, HumanMessage]
 6.   ├─ 上下文压缩: compact_messages() / trim_messages()
 7.   ├─ LLM 推理 → AIMessage(tool_calls=[read_file("app.py")])
 8.   └─ 返回 {messages: [AIMessage], llm_calls: 1}
 9. 
10. [should_continue] → tool_calls 存在 → "confirm_node"
11. 
12. [confirm_node 节点]
13.   ├─ 审批模式检查 (never/file/task)
14.   ├─ 只读 Skill 拦截检查
15.   ├─ 用户交互确认 (如需要)
16.   └─ 放行 → {messages: []}
17. 
18. [should_continue_after_confirm] → "tool_node"
19. 
20. [tool_node 节点]
21.   ├─ 执行 read_file("app.py")
22.   └─ 返回 ToolMessage(content=文件内容)
23. 
24. [post_tool_node 节点]
25.   ├─ _ingest_tool_messages(): 工具结果 > 130行? → ingest_tool_result() 截断为头尾
26.   ├─ extract_edited_paths() → 本轮暂无修改
27.   └─ 返回 {pending_verification: False}
28. 
29. [llm_call 节点] (第二次)
30.   ├─ 构建消息: [SystemPrompt, TodoList, ..., ToolMessage(截断后的文件内容)]
31.   ├─ 上下文压缩检查 (仍在预算内，跳过)
32.   ├─ LLM 推理 → AIMessage(tool_calls=[edit_file("app.py", ...)])
33.   └─ 返回 {messages: [AIMessage], llm_calls: 2}
34. 
35. [should_continue] → tool_calls 存在 → "confirm_node"
36. 
37. [confirm_node] → 用户确认 → 放行
38. 
39. [tool_node] → 执行 edit_file → ToolMessage(成功)
40. 
41. [post_tool_node]
42.   ├─ _ingest_tool_messages(): 小结果不截断
43.   ├─ extract_edited_paths() → ["app.py"]
44.   └─ 返回 {pending_verification: True, pending_verification_paths: ["app.py"]}
45. 
46. [should_continue] → pending_verification → "verify_node"
47. 
48. [verify_node]
49.   ├─ build_verification_tool_calls(["app.py"])
50.   ├─ 构造 read_file("app.py") + run_command("python -m py_compile app.py")
51.   └─ 返回 {messages: [AIMessage(tool_calls=[...])]}
52. 
53. [tool_node] → 执行验证工具 → ToolMessage(验证结果)
54. 
55. [post_tool_node] → _ingest_tool_messages(): 验证消息压缩为摘要
55. 
56. [llm_call 节点] (第三次)
57.   ├─ LLM 看到验证结果: "文件语法正确"
58.   ├─ LLM 推理 → AIMessage("已在 app.py 添加健康检查接口...")
59.   └─ 返回 {messages: [AIMessage(纯文本)]}
60. 
61. [should_continue] → 无 tool_calls, 无 pending_verification → END
62. 
63. main loop:
64.   ├─ 累积消息到 history
65.   ├─ session_store.save_session(history, events, skill_manager.active)
66.   ├─ skill_manager.consume_changed() → False (本轮未切换 skill)
67.   └─ 打印结果给用户
```

## 依赖

### 后端 (Python)

- Python >= 3.10
- langgraph == 1.1.9
- langchain-core >= 1.0.0
- langchain-openai >= 1.0.0
- langchain-mcp-adapters == 0.2.2
- prompt-toolkit >= 3.0.0
- pyyaml >= 6.0
- fastapi >= 0.109.0
- uvicorn >= 0.27.0
- aiosqlite >= 0.20.0
- pydantic >= 2.0.0

### 前端 (Vue)

- Vue 3.5+
- TypeScript 6.0+
- Vite 8.0+
# code-agent
