from __future__ import annotations

import os

from langchain_openai import ChatOpenAI

from code_agent.config import AgentConfig

# DeepSeek V3.2 在有上下文压力时，内部思考（thinking）会消耗 completion token
# 预算。若不显式设置 max_tokens，模型可能无限思考导致超时，或只吐出几个字。
# 默认取上下文窗口的 20% 作为最大输出 token，确保可见内容有足够空间。
# 可通过 LLM_MAX_OUTPUT_TOKENS 环境变量覆盖。
_DEFAULT_MAX_OUTPUT_RATIO = 0.20


def _resolve_max_tokens(config: AgentConfig) -> int:
    raw = os.environ.get("LLM_MAX_OUTPUT_TOKENS", "").strip()
    if raw:
        return int(raw)
    return int(config.llm_max_context_tokens * _DEFAULT_MAX_OUTPUT_RATIO)


def build_chat_model(config: AgentConfig) -> ChatOpenAI:
    """根据已校验的项目配置创建聊天模型客户端。"""
    return ChatOpenAI(
        api_key=config.llm_api_key,
        base_url=config.llm_base_url,
        model=config.llm_model_id,
        timeout=config.llm_timeout,
        temperature=0,
        streaming=True,
        max_tokens=_resolve_max_tokens(config),
    )
