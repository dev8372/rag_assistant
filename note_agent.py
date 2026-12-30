"""
note_agent.py - 基于 Function Calling 与人工确认（Human-in-the-loop）的知识库笔记 Agent
====================================================================================
架构演进说明（考研复试高分亮点：从只读 RAG 演进为可控读写 Agent）：
1. 只读工具自动执行（ReAct Loop）：
   - `list_knowledge_notes`：查看现有 public / private 笔记列表，避免模型瞎编文件名。
   - `read_knowledge_note`：读取目标笔记原文，便于精准追加或局部替换。
2. 写操作拦截与人工确认（Human-in-the-loop）：
   - 模型调用 `propose_note_change` 时**绝不直接修改硬盘**，而是校验路径安全并生成
     修改前后对比（Unified Diff）与完整预览，封装为 `PendingNoteAction` 交给前端展示。
   - 仅当用户在界面点击「确认写入并增量更新索引」后，才调用 `apply_note_action` 落盘，
     并通过 `ingest.upsert_document_to_kb` 完成单文档增量向量化 + BM25 热刷新。
3. 问答与防幻觉兼容：
   - 当用户仅提问知识库内容时，模型不调用写工具，严格遵循 RAG 防幻觉规则作答并标注出处。
"""

from __future__ import annotations

import difflib
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ingest import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_DOCS_DIR,
    DEFAULT_EMBEDDING_MODEL,
    _format_rel_path,
    _read_text_file,
    upsert_document_to_kb,
)
from rag_engine import RAGEngine, RetrievedChunk

# 允许 Agent 创建或编辑的纯文本笔记扩展名（禁止写入可执行脚本等不安全后缀）
WRITABLE_EXTENSIONS = {".md", ".txt"}

# =========================================================
# OpenAI 兼容 Function Calling 工具声明（兼容 DeepSeek / Qwen / Ollama）
# =========================================================
NOTE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_knowledge_notes",
            "description": "列出当前允许访问范围内的知识库笔记文件（.md / .txt），用于在增改笔记前确认准确的文件名和目录。",
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {
                        "type": "string",
                        "enum": ["all", "public", "private"],
                        "description": "要列出的目录范围：all（全部）、public（公开笔记）或 private（本地私密笔记）。",
                    }
                },
                "required": ["scope"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_knowledge_note",
            "description": "读取指定知识库笔记的原文内容，以便在追加或修改内容前保持原有排版风格并避免重复。",
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {
                        "type": "string",
                        "enum": ["public", "private"],
                        "description": "文件所属目录范围（public 或 private）。",
                    },
                    "file_name": {
                        "type": "string",
                        "description": "笔记文件名（不含路径，例如 03_操作系统_进程死锁与PV操作.md 或 my_profile.md）。",
                    },
                },
                "required": ["scope", "file_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_note_change",
            "description": (
                "提交一份知识库笔记的新增、追加或局部替换提案（不会立即写入硬盘，而是生成变更预览等待用户人工确认）。"
                "当用户要求记录、新增、追加、整理或修改某篇笔记时，必须调用此工具。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["append", "create", "replace"],
                        "description": (
                            "操作类型：append（向已有笔记末尾追加内容）、"
                            "create（新建一篇不存在的笔记）、"
                            "replace（将原文中的 target_text 精准替换为 content）。"
                        ),
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["public", "private"],
                        "description": "目标目录范围：公开学习笔记放 public，个人隐私/计划/健身记录放 private。",
                    },
                    "file_name": {
                        "type": "string",
                        "description": "目标笔记文件名（如 my_profile.md 或 04_计算机网络_TCP三次握手.md，仅支持 .md / .txt）。",
                    },
                    "content": {
                        "type": "string",
                        "description": "要追加的文本、新建文档的完整正文，或 replace 模式下用于替换的新文本（建议使用规范 Markdown）。",
                    },
                    "summary": {
                        "type": "string",
                        "description": "用一句话简要概括本次修改的目的和主要变更内容，展示给用户确认。",
                    },
                    "target_text": {
                        "type": "string",
                        "description": "仅当 action='replace' 时必填：需要被替换的原文档精确子串（请先调用 read_knowledge_note 确认原文）。",
                    },
                },
                "required": ["action", "scope", "file_name", "content", "summary"],
            },
        },
    },
]


AGENT_SYSTEM_PROMPT = """你是一个严谨的「个人知识库 RAG + 笔记管家 Agent」。你同时具备两种能力：

【能力 1：知识库问答（只读）】
- 当用户在提问、查询知识点或复盘已有记录时，你必须**严格且仅基于**用户消息中提供的【参考知识片段】作答，并自然注明来源文件名，例如“（来源：03_操作系统_进程死锁与PV操作.md）”。
- 严禁依靠外部预训练知识编造答案；如果【参考知识片段】无法回答该问题，请明确回复：“知识库中未提及。”。

【能力 2：对话增改知识库笔记（Function Calling + 人工确认）】
- 当用户明确要求**记录、新增、追加、修改或整理写入**知识库笔记时：
  1. 若不确定目标文件名，先调用 `list_knowledge_notes` 查看现有文件。
  2. 若要追加或修改已有文档，建议先调用 `read_knowledge_note` 查看原文结构，确保 Markdown 标题层级和风格一致。
  3. 准备好内容后，**必须调用 `propose_note_change`** 生成修改提案，等待用户在界面点击「确认写入」。
  4. **严禁**在不调用 `propose_note_change` 的情况下口头宣称“已为你写入/修改成功”。
- 隐私分流原则：
  - 公开课程笔记、技术总结默认放入 `public`；
  - 个人信息、考研时间表、健身/日常记录、错题反思等私密信息优先放入 `private`（或严格按用户指定目录）。
- 当前会话允许访问的隐私范围：`{allowed_scope}`。如果用户请求操作超出当前允许范围的目录（例如当前锁定仅 `public` 却要求读写 `private`），请礼貌提示用户在左侧边栏切换检索范围后再试。
"""


@dataclass
class PendingNoteAction:
    """挂起等待用户人工确认（Human-in-the-loop）的笔记写入提案。"""

    proposal_id: str
    action: str  # "append" | "create" | "replace"
    scope: str  # "public" | "private"
    file_name: str
    rel_path: str
    summary: str
    before_content: str
    after_content: str
    diff_text: str
    target_exists: bool


@dataclass
class AgentResponse:
    """Agent 单轮交互的完整返回结果。"""

    answer: str
    sources: list[RetrievedChunk]
    mode: str
    scope: str
    model: str
    pending_action: PendingNoteAction | None = None
    tool_trace: list[dict[str, Any]] = field(default_factory=list)


def _is_scope_allowed(requested_scope: str, active_scope: str) -> bool:
    """校验工具请求的目录范围是否符合当前侧边栏设定的隐私隔离边界。"""
    if active_scope == "all":
        return True
    return requested_scope == active_scope


def _resolve_safe_note_path(
    scope: str,
    file_name: str,
    docs_dir: Path | str = DEFAULT_DOCS_DIR,
) -> tuple[Path, str]:
    """
    安全解析并校验笔记文件路径，防止目录穿越与非法扩展名写入。

    Returns:
        (绝对文件路径, 规范化后的纯文件名)
    """
    if scope not in {"public", "private"}:
        raise ValueError(f"非法的目录范围 scope='{scope}'，仅允许 'public' 或 'private'。")

    raw_name = (file_name or "").strip()
    if not raw_name:
        raise ValueError("文件名不能为空。")

    # 拦截路径分隔符与目录穿越特征
    if "/" in raw_name or "\\" in raw_name or ".." in raw_name:
        raise ValueError(f"文件名 '{raw_name}' 不能包含路径分隔符或 '..'，请仅提供纯文件名。")
    if raw_name.startswith("."):
        raise ValueError(f"不允许操作隐藏文件 '{raw_name}'。")

    candidate = Path(raw_name)
    if not candidate.suffix:
        raw_name = f"{raw_name}.md"
        candidate = Path(raw_name)

    if candidate.suffix.lower() not in WRITABLE_EXTENSIONS:
        raise ValueError(
            f"不支持写入扩展名 '{candidate.suffix}'，仅允许纯文本笔记 {sorted(WRITABLE_EXTENSIONS)}。"
        )

    scope_dir = (Path(docs_dir) / scope).resolve()
    target_path = (scope_dir / candidate.name).resolve()

    # 二次绝对路径边界校验，确保绝不逃逸出 docs/<scope>/
    try:
        target_path.relative_to(scope_dir)
    except ValueError as exc:
        raise ValueError("安全校验失败：目标路径超出了允许的知识库目录范围。") from exc

    return target_path, candidate.name


def list_notes_tool(
    requested_scope: str,
    active_scope: str,
    docs_dir: Path | str = DEFAULT_DOCS_DIR,
) -> dict[str, Any]:
    """只读工具：列出允许范围内的 .md / .txt 笔记文件。"""
    docs_path = Path(docs_dir)
    scopes_to_scan: list[str]
    if active_scope == "all":
        scopes_to_scan = ["public", "private"] if requested_scope == "all" else [requested_scope]
    else:
        if requested_scope not in {"all", active_scope}:
            return {
                "ok": False,
                "error": f"当前侧边栏已锁定隐私范围为 '{active_scope}'，无权查看 '{requested_scope}' 目录。",
            }
        scopes_to_scan = [active_scope]

    notes: list[dict[str, Any]] = []
    for sc in scopes_to_scan:
        sc_dir = docs_path / sc
        if not sc_dir.exists():
            continue
        for p in sorted(sc_dir.iterdir()):
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in WRITABLE_EXTENSIONS:
                try:
                    char_count = len(_read_text_file(p))
                except Exception:
                    char_count = 0
                notes.append(
                    {
                        "scope": sc,
                        "file_name": p.name,
                        "rel_path": _format_rel_path(p, docs_path),
                        "char_count": char_count,
                    }
                )

    return {"ok": True, "active_scope": active_scope, "notes": notes}


def read_note_tool(
    scope: str,
    file_name: str,
    active_scope: str,
    docs_dir: Path | str = DEFAULT_DOCS_DIR,
    max_chars: int = 6000,
) -> dict[str, Any]:
    """只读工具：读取允许范围内的单篇笔记原文。"""
    if not _is_scope_allowed(scope, active_scope):
        return {
            "ok": False,
            "error": f"当前侧边栏已锁定隐私范围为 '{active_scope}'，无权读取 '{scope}' 目录下的文件。",
        }

    try:
        target_path, safe_name = _resolve_safe_note_path(scope, file_name, docs_dir=docs_dir)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    if not target_path.exists():
        return {
            "ok": False,
            "error": f"文件 docs/{scope}/{safe_name} 不存在。若需新建请使用 action='create'。",
        }

    content = _read_text_file(target_path)
    truncated = len(content) > max_chars
    display_content = content[:max_chars] + ("\n\n...[内容过长已截断]" if truncated else "")
    return {
        "ok": True,
        "scope": scope,
        "file_name": safe_name,
        "char_count": len(content),
        "truncated": truncated,
        "content": display_content,
    }


def build_unified_diff(before_text: str, after_text: str, rel_path: str) -> str:
    """生成标准 Unified Diff 文本，供前端清晰展示增删行对比。"""
    before_lines = before_text.splitlines(keepends=True)
    after_lines = after_text.splitlines(keepends=True)
    diff_iter = difflib.unified_diff(
        before_lines,
        after_lines,
        fromfile=f"a/{rel_path} (修改前)",
        tofile=f"b/{rel_path} (修改后)",
        n=3,
    )
    diff_str = "".join(diff_iter).strip()
    return diff_str or "（内容无文本差异）"


def build_note_proposal(
    action: str,
    scope: str,
    file_name: str,
    content: str,
    summary: str,
    active_scope: str,
    target_text: str = "",
    docs_dir: Path | str = DEFAULT_DOCS_DIR,
) -> tuple[PendingNoteAction | None, str | None]:
    """
    校验并构造待人工确认的笔记修改提案（仅在内存中计算预览与 Diff，绝不写入硬盘）。

    Returns:
        (PendingNoteAction, None) 若成功；或 (None, 错误说明) 若校验失败（供模型自我纠错）。
    """
    if action not in {"append", "create", "replace"}:
        return None, f"不支持的操作类型 action='{action}'，仅支持 append / create / replace。"

    if not _is_scope_allowed(scope, active_scope):
        return (
            None,
            f"当前侧边栏已锁定隐私范围为 '{active_scope}'，无法向 '{scope}' 目录写入笔记。"
            f"请提示用户在左侧边栏切换检索范围后再试。",
        )

    if not (content or "").strip():
        return None, "写入内容 content 不能为空。"

    try:
        target_path, safe_name = _resolve_safe_note_path(scope, file_name, docs_dir=docs_dir)
    except ValueError as exc:
        return None, str(exc)

    docs_path = Path(docs_dir)
    rel_path = f"docs/{scope}/{safe_name}"
    if target_path.exists():
        rel_path = _format_rel_path(target_path, docs_path)

    exists = target_path.exists()
    before_content = _read_text_file(target_path) if exists else ""
    clean_new_content = content.replace("\r\n", "\n").strip()

    if action == "create":
        if exists:
            return (
                None,
                f"文件 {rel_path} 已存在，不能用 create 直接覆盖。"
                "请改用 action='append' 追加内容，或先 read_knowledge_note 后用 action='replace' 局部修改。",
            )
        after_content = clean_new_content + "\n"

    elif action == "append":
        if exists and before_content.strip():
            after_content = before_content.rstrip("\n") + "\n\n" + clean_new_content + "\n"
        else:
            # 目标文件不存在或为空时，优雅转为首段写入
            after_content = clean_new_content + "\n"

    else:  # replace
        if not exists:
            return None, f"文件 {rel_path} 不存在，无法执行 replace 操作。"
        clean_target = (target_text or "").replace("\r\n", "\n")
        if not clean_target.strip():
            return None, "action='replace' 时必须提供非空的 target_text（待替换的原文片段）。"
        normalized_before = before_content.replace("\r\n", "\n")
        if clean_target not in normalized_before:
            return (
                None,
                f"在 {rel_path} 中未找到与 target_text 完全匹配的原文片段。"
                "请先调用 read_knowledge_note 查看最新原文后重试。",
            )
        after_content = normalized_before.replace(clean_target, clean_new_content, 1)
        if not after_content.endswith("\n"):
            after_content += "\n"

    diff_text = build_unified_diff(before_content, after_content, rel_path)
    proposal = PendingNoteAction(
        proposal_id=uuid.uuid4().hex[:10],
        action=action,
        scope=scope,
        file_name=safe_name,
        rel_path=rel_path,
        summary=(summary or f"对 {rel_path} 执行 {action} 操作").strip(),
        before_content=before_content,
        after_content=after_content,
        diff_text=diff_text,
        target_exists=exists,
    )
    return proposal, None


def apply_note_action(
    proposal: PendingNoteAction,
    override_content: str | None = None,
    docs_dir: Path | str = DEFAULT_DOCS_DIR,
    chroma_dir: Path | str = DEFAULT_CHROMA_DIR,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, Any]:
    """
    用户点击「确认写入」后真正执行磁盘落盘 + 单文档增量索引更新（Upsert）。
    """
    target_path, safe_name = _resolve_safe_note_path(
        scope=proposal.scope,
        file_name=proposal.file_name,
        docs_dir=docs_dir,
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)

    final_content = override_content if override_content is not None else proposal.after_content
    final_content = final_content.replace("\r\n", "\n")
    if final_content and not final_content.endswith("\n"):
        final_content += "\n"

    # 1. 安全落盘（UTF-8）
    target_path.write_text(final_content, encoding="utf-8")

    # 2. 增量更新 Chroma 向量索引（只重算当前被修改的单个文件）
    upsert_stats = upsert_document_to_kb(
        file_path=target_path,
        docs_dir=docs_dir,
        chroma_dir=chroma_dir,
        embedding_model_name=embedding_model_name,
    )

    return {
        "file_name": safe_name,
        "rel_path": upsert_stats["rel_path"],
        "scope": upsert_stats["scope"],
        "action": proposal.action,
        "removed_chunks": upsert_stats["removed_chunks"],
        "added_chunks": upsert_stats["added_chunks"],
        "elapsed_seconds": upsert_stats["elapsed_seconds"],
    }


class NoteAgent:
    """结合 RAG 检索与 Function Calling 笔记管理能力的轻量级 Agent。"""

    def __init__(
        self,
        engine: RAGEngine,
        docs_dir: Path | str = DEFAULT_DOCS_DIR,
    ) -> None:
        self.engine = engine
        self.docs_dir = Path(docs_dir)

    def _serialize_assistant_message(self, message: Any) -> dict[str, Any]:
        """将 OpenAI SDK 返回的带 tool_calls 的消息转为标准字典以续传多轮工具循环。"""
        payload: dict[str, Any] = {
            "role": "assistant",
            "content": message.content or "",
        }
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments or "{}",
                    },
                }
                for tc in message.tool_calls
            ]
        return payload

    def chat(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 3,
        scope: str = "all",
        chat_history: list[dict[str, str]] | None = None,
        temperature: float = 0.1,
        max_tool_steps: int = 4,
    ) -> AgentResponse:
        """
        Agent 统一对话入口：
        1. 先执行 RAG 检索（若知识库已就绪），把参考片段作为上下文提供给模型。
        2. 携带 `NOTE_TOOLS` 进入 ReAct Tool-Calling 循环：
           - 若为纯知识问答：不调用写工具，按防幻觉规则直接回答并附带来源。
           - 若为笔记增改指令：自动执行只读工具了解现有文档，再调用 `propose_note_change`
             生成预览与 Diff 并挂起等待人工确认（Human-in-the-loop）。
        """
        sources: list[RetrievedChunk] = []
        if self.engine.is_ready():
            sources = self.engine.retrieve(query=query, mode=mode, top_k=top_k, scope=scope)

        context_text = self.engine.build_context(sources)
        system_prompt = AGENT_SYSTEM_PROMPT.format(allowed_scope=scope)

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

        # 带入最近 3 轮精简历史，维持多轮上下文连贯性
        if chat_history:
            for msg in chat_history[-6:]:
                role = msg.get("role")
                content = msg.get("content", "")
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})

        user_prompt = (
            f"【参考知识片段（检索模式：{mode}，范围：{scope}）】\n{context_text}\n\n"
            f"【用户消息】\n{query}"
        )
        messages.append({"role": "user", "content": user_prompt})

        client = self.engine._get_llm_client()
        tool_trace: list[dict[str, Any]] = []

        for _step in range(max_tool_steps):
            completion = client.chat.completions.create(
                model=self.engine.llm_model,
                messages=messages,
                tools=NOTE_TOOLS,
                tool_choice="auto",
                temperature=temperature,
            )
            assistant_msg = completion.choices[0].message
            tool_calls = assistant_msg.tool_calls or []

            # 若模型未请求调用工具，直接返回最终自然语言回答
            if not tool_calls:
                final_text = (assistant_msg.content or "").strip() or "知识库中未提及。"
                return AgentResponse(
                    answer=final_text,
                    sources=sources,
                    mode=mode,
                    scope=scope,
                    model=self.engine.llm_model,
                    pending_action=None,
                    tool_trace=tool_trace,
                )

            messages.append(self._serialize_assistant_message(assistant_msg))

            # 依次处理本轮模型触发的 Tool Calls
            for tc in tool_calls:
                fn_name = tc.function.name
                try:
                    fn_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    fn_args = {}

                if fn_name == "list_knowledge_notes":
                    req_scope = str(fn_args.get("scope", "all"))
                    res = list_notes_tool(
                        requested_scope=req_scope,
                        active_scope=scope,
                        docs_dir=self.docs_dir,
                    )
                    tool_trace.append(
                        {"tool": fn_name, "args": fn_args, "ok": res.get("ok", False)}
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(res, ensure_ascii=False),
                        }
                    )

                elif fn_name == "read_knowledge_note":
                    req_scope = str(fn_args.get("scope", "public"))
                    req_file = str(fn_args.get("file_name", ""))
                    res = read_note_tool(
                        scope=req_scope,
                        file_name=req_file,
                        active_scope=scope,
                        docs_dir=self.docs_dir,
                    )
                    tool_trace.append(
                        {"tool": fn_name, "args": fn_args, "ok": res.get("ok", False)}
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(res, ensure_ascii=False),
                        }
                    )

                elif fn_name == "propose_note_change":
                    proposal, err = build_note_proposal(
                        action=str(fn_args.get("action", "append")),
                        scope=str(fn_args.get("scope", "public")),
                        file_name=str(fn_args.get("file_name", "")),
                        content=str(fn_args.get("content", "")),
                        summary=str(fn_args.get("summary", "")),
                        active_scope=scope,
                        target_text=str(fn_args.get("target_text", "")),
                        docs_dir=self.docs_dir,
                    )
                    if proposal is not None:
                        tool_trace.append(
                            {
                                "tool": fn_name,
                                "args": {
                                    "action": proposal.action,
                                    "scope": proposal.scope,
                                    "file_name": proposal.file_name,
                                    "summary": proposal.summary,
                                },
                                "ok": True,
                            }
                        )
                        action_cn = {
                            "append": "追加内容",
                            "create": "新建笔记",
                            "replace": "局部修改",
                        }.get(proposal.action, proposal.action)
                        guide_text = (
                            f"已为你生成笔记 **{action_cn}** 提案：**`{proposal.rel_path}`**\n\n"
                            f"- **修改摘要**：{proposal.summary}\n"
                            f"- 请核对下方变更对比（Diff）与写入预览，确认无误后点击 **「✅ 确认写入并增量更新索引」** 才会真正落盘生效。"
                        )
                        return AgentResponse(
                            answer=guide_text,
                            sources=sources,
                            mode=mode,
                            scope=scope,
                            model=self.engine.llm_model,
                            pending_action=proposal,
                            tool_trace=tool_trace,
                        )

                    # 若提案参数校验失败（如 target_text 未命中），把错误信息回传给模型自我纠错
                    tool_trace.append(
                        {"tool": fn_name, "args": fn_args, "ok": False, "error": err}
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps({"ok": False, "error": err}, ensure_ascii=False),
                        }
                    )

                else:
                    err_msg = f"未知工具：{fn_name}"
                    tool_trace.append({"tool": fn_name, "args": fn_args, "ok": False, "error": err_msg})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps({"ok": False, "error": err_msg}, ensure_ascii=False),
                        }
                    )

        # 超过最大工具调用步数时的安全兜底回复
        return AgentResponse(
            answer="本次工具调用步骤已达上限，请尝试更明确地指定目标文件名和要修改的内容。",
            sources=sources,
            mode=mode,
            scope=scope,
            model=self.engine.llm_model,
            pending_action=None,
            tool_trace=tool_trace,
        )
