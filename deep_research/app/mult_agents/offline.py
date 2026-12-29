"""离线自检模型：不联网、不调用真实大模型，用于验证链路连通性。

开启方式：环境变量 DEEP_RESEARCH_OFFLINE=1
用途：在还没有 DASHSCOPE_API_KEY 的情况下，确认「意图 → 规划 → 检索 → 裁判 → 分析 → 撰写」
整条图能跑通、能产出报告、能写记忆、能被 MCP 正常返回。

注意：离线模式不对真实问题做任何推理，也不伪造检索来源，产出仅代表「链路通」，
绝不能当作研究结论使用。
"""

import os

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

OFFLINE_MARK = "〔离线自检占位〕"

OFFLINE_BODY = (
    f"{OFFLINE_MARK} 当前未配置 DASHSCOPE_API_KEY，本节点返回占位内容，仅用于验证链路连通性。\n"
    "请配置真实模型密钥后重新运行，以获得真正的研究结论。"
)


def offline_enabled() -> bool:
    return os.getenv("DEEP_RESEARCH_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}


class OfflineChatModel(BaseChatModel):
    """固定返回占位文本的假模型。

    各节点的 JSON 解析会失败并回落到内置 fallback 逻辑，
    这样整张图仍能完整走完，而不是抛异常中断。
    """

    @property
    def _llm_type(self) -> str:
        return "deep-research-offline-stub"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        message = AIMessage(content=OFFLINE_BODY)
        return ChatResult(generations=[ChatGeneration(message=message)])
