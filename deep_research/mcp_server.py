#!/usr/bin/env python
"""WorkBuddy MCP 接入层。

把 app/mult_agents 的多智能体深度研究链路，按 MCP（Model Context Protocol）
stdio 传输暴露为工具，供 WorkBuddy 在对话中直接调用。

协议要点：
- stdout 只留给 JSON-RPC 帧，业务代码里的 print() 一律重定向到 stderr；
- 日志写 stderr，不污染协议流；
- 长耗时任务通过 ctx.info() 推送阶段进度，避免调用方以为挂死。

运行方式（不要手动执行，由 WorkBuddy 拉起）：
    .venv/Scripts/python.exe mcp_server.py
自检：
    .venv/Scripts/python.exe mcp_server.py --check
"""

import builtins
import json
import logging
import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------- 协议隔离
_real_print = builtins.print


def _protocol_safe_print(*args, **kwargs):
    """任何 print 都改走 stderr，防止写坏 MCP 的 stdout 帧。"""
    kwargs["file"] = sys.stderr
    _real_print(*args, **kwargs)


builtins.print = _protocol_safe_print

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

logging.basicConfig(
    level=os.getenv("DEEP_RESEARCH_LOG_LEVEL", "INFO").upper(),
    stream=sys.stderr,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("deep_research.mcp")

from mcp.server.fastmcp import Context, FastMCP  # noqa: E402

from backend.service import WorkflowService  # noqa: E402
from mult_agents.config import NEUTRALIZED_ENV_VARS  # noqa: E402  占位符在此模块导入时统一净化
from mult_agents.offline import offline_enabled  # noqa: E402

CONFIG_PATH = Path(os.getenv("DEEP_RESEARCH_CONFIG", str(ROOT / "config.workbuddy.json")))
OUTPUT_DIR = Path(os.getenv("DEEP_RESEARCH_OUTPUT_DIR", str(ROOT / "output")))

SERVICE = WorkflowService(config_path=str(CONFIG_PATH))

mcp = FastMCP(
    name="deep-research",
    instructions=(
        "多智能体深度研究引擎。当用户需要联网调研、资料汇总、多轮取证后产出结构化研究报告时调用 "
        "deep_research。它会依次执行 意图识别 → 规划 → 网络检索 → 本地知识库检索 → 证据裁判 → 分析 → 反思补搜 → 撰写报告。"
        "调用前先用 deep_research_status 确认引擎是否就绪。"
    ),
)


# ---------------------------------------------------------------- 工具实现
def _resolve_thread_id(thread_id: str | None) -> str:
    """未指定线程时每次独立成线，避免checkpoint串味。"""
    return thread_id or f"wb-{uuid.uuid4().hex[:12]}"


def _readiness() -> dict:
    config_exists = CONFIG_PATH.exists()
    bocha_key = os.getenv("BOCHA_API_KEY", "").strip()
    try:
        from mult_agents.config import AppConfig

        base = AppConfig.from_file(str(CONFIG_PATH)) if config_exists else None
        config_error = ""
    except Exception as exc:  # noqa: BLE001
        base = None
        config_error = f"{type(exc).__name__}: {exc}"
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip() or str(getattr(base, "api_key", "") or "")
    if api_key == "offline-mode":  # 离线模式塞的哨兵值，不应被当成「已配置密钥」
        api_key = ""
    return {
        "config_path": str(CONFIG_PATH),
        "config_exists": config_exists,
        "config_error": config_error,
        "model": getattr(base, "model", os.getenv("MODEL", "qwen-plus")),
        "api_key_configured": bool(api_key),
        "bocha_key_configured": bool(bocha_key),
        "memory_enabled": bool(getattr(base, "enable_memory", False)),
        "short_term_backend": getattr(base, "short_term_backend", ""),
        "long_term_backend": getattr(base, "long_term_backend", ""),
        "checkpointer_backend": getattr(base, "checkpointer_backend", ""),
        "milvus_enabled": bool(getattr(base, "enable_milvus", False)),
        "offline_mode": offline_enabled(),
        "neutralized_placeholder_env": list(NEUTRALIZED_ENV_VARS),
        "ready": bool(config_exists and not config_error and (api_key or offline_enabled())),
    }


@mcp.tool()
async def deep_research_status() -> str:
    """检查深度研究引擎是否就绪：配置、模型密钥、记忆后端、检索密钥状态。"""
    return json.dumps(_readiness(), ensure_ascii=False, indent=2)


@mcp.tool()
async def deep_research(
    query: str,
    ctx: Context,
    user_id: str = "workbuddy",
    thread_id: str | None = None,
    max_iterations: int = 3,
    enable_memory: bool | None = None,
    save_report: bool = False,
) -> str:
    """执行一次多智能体深度研究，返回最终报告正文。

    Args:
        query: 研究问题，尽量具体（含时间范围、地域、关注维度效果更好）。
        user_id: 记忆归属用户，保持默认即可。
        thread_id: 会话线程；同一线程复用可延续上下文，留空则每次独立。
        max_iterations: 反思补搜轮数，1-6，越大越深也越慢。
        enable_memory: 是否启用跨会话记忆，留空走配置文件默认值。
        save_report: 为 True 时同时把报告写入 output/ 目录并返回文件路径。
    """
    if not query or not query.strip():
        raise ValueError("query 不能为空")

    ready = _readiness()
    if not ready["api_key_configured"] and not ready["offline_mode"]:
        raise RuntimeError(
            "DASHSCOPE_API_KEY 未配置。深度研究链路的每个节点都要调用 Qwen 模型，"
            f"请在 {ROOT / '.env'} 中填写 DASHSCOPE_API_KEY 后重试。"
        )

    thread = _resolve_thread_id(thread_id)
    iterations = max(1, min(int(max_iterations or 3), 6))
    await ctx.info(f"深度研究启动 | thread={thread} | 轮数上限={iterations}")

    final_text = ""
    phases: list[str] = []
    async for event in SERVICE.stream_events(
        query=query,
        user_id=user_id,
        thread_id=thread,
        tenant_id="workbuddy",
        max_iterations=iterations,
        enable_memory=enable_memory,
    ):
        event_type = event.get("type")
        if event_type == "phase":
            node = str(event.get("node", ""))
            phases.append(node)
            await ctx.info(f"[{len(phases)}] {event.get('message', node)}")
        elif event_type == "route":
            await ctx.info(str(event.get("message", "")))
        elif event_type == "final":
            final_text = str(event.get("final", "") or "")
        elif event_type == "error":
            raise RuntimeError(f"研究链路执行失败: {event.get('message')}")

    if not final_text.strip():
        raise RuntimeError("研究链路未产出报告内容，请检查后端日志。")

    if save_report:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = "".join(ch for ch in query[:40] if ch not in '\\/:*?"<>|').strip() or "report"
        target = OUTPUT_DIR / f"{safe_name}-{thread}.md"
        target.write_text(final_text, encoding="utf-8")
        await ctx.info(f"报告已保存: {target}")
        return f"{final_text}\n\n---\n报告文件: {target}"

    return final_text


@mcp.tool()
def deep_research_remember(text: str, category: str = "user_fact", user_id: str = "workbuddy") -> str:
    """把一条事实/偏好写进长期记忆，后续研究自动带上。"""
    if not text.strip():
        raise ValueError("text 不能为空")
    SERVICE.remember(user_id=user_id, tenant_id="workbuddy", text=text.strip(), category=category)
    return f"已写入长期记忆 | user={user_id} | category={category}"


def main() -> None:
    if "--check" in sys.argv:
        report = _readiness()
        _real_print(json.dumps(report, ensure_ascii=False, indent=2))
        _real_print("\nMCP 自检：配置读取完成，stdio 服务可启动。")
        raise SystemExit(0 if report["ready"] else 2)
    logger.info("deep-research MCP server 启动 | config=%s", CONFIG_PATH)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
