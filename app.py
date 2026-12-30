"""
app.py - 基于 Streamlit 的轻量级 RAG + Human-in-the-loop Agent 个人知识库系统
============================================================================
界面功能：
1. 左侧边栏：
   - 知识库实时切片统计（总计 / public / private）
   - 交互模式切换：🤖 Agent 模式（问答 + 对话增改笔记） / 📖 纯只读 RAG 问答
   - 检索模式切换：向量 + BM25 混合检索 / 纯向量检索
   - 检索范围隔离：全部 / 仅 public / 仅 private
   - 文档上传管理：支持上传 .md / .txt / .pdf 并指定存入 docs/public/ 或 docs/private/
   - 一键全量重建知识库：调用 ingest.build_knowledge_base() 重建索引并热重载引擎
2. 右侧主界面：
   - 多轮对话交互区 + 快捷示例问题（涵盖 408 问答、防幻觉拒答、Agent 笔记增改）
   - 每条回答下方附带可折叠「引用来源原文」与可选「Agent 工具调用轨迹」
   - 当 Agent 触发写入提案时，弹出「Human-in-the-loop 人工确认卡片」（含 Unified Diff、
     可微调全文预览、「确认写入并增量更新索引」与「取消」按钮）

启动方式：
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from ingest import DEFAULT_DOCS_DIR, build_knowledge_base
from note_agent import NoteAgent, PendingNoteAction, apply_note_action
from rag_engine import RAGEngine, RetrievedChunk

# 页面基础配置
st.set_page_config(
    page_title="RAG 个人知识库问答系统",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="正在初始化 RAG 引擎与本地向量库...")
def get_rag_engine() -> RAGEngine:
    """使用 Streamlit 全局资源缓存，避免每次界面刷新重复加载 BGE 模型。"""
    return RAGEngine()


def _serialize_sources(sources: list[RetrievedChunk]) -> list[dict[str, Any]]:
    """将 RetrievedChunk 列表序列化为普通字典，便于存入 session_state。"""
    return [
        {
            "file_name": s.file_name,
            "rel_path": s.rel_path,
            "scope": s.scope,
            "chunk_index": s.chunk_index,
            "score": s.score,
            "vector_score": s.vector_score,
            "bm25_score": s.bm25_score,
            "retrieval_mode": s.retrieval_mode,
            "content": s.content,
        }
        for s in sources
    ]


def _render_sources_expander(sources: list[dict[str, Any]]) -> None:
    """在助手回答下方渲染可折叠的「引用来源原文」面板。"""
    if not sources:
        with st.expander("📎 引用来源原文（无命中片段）", expanded=False):
            st.caption("本次检索未命中有效知识库切片。")
        return

    with st.expander(f"📎 引用来源原文（共 {len(sources)} 条）", expanded=False):
        for idx, src in enumerate(sources, start=1):
            scope = src.get("scope", "public")
            scope_badge = "🔒 `private`" if scope == "private" else "🟢 `public`"
            mode = src.get("retrieval_mode", "hybrid")

            if mode == "hybrid":
                score_desc = (
                    f"RRF 综合分: `{src['score']:.5f}` "
                    f"(向量相似度: `{src['vector_score']:.4f}` | BM25: `{src['bm25_score']:.4f}`)"
                )
            else:
                score_desc = f"余弦相似度: `{src['score']:.4f}`"

            st.markdown(
                f"**[{idx}] {src['file_name']}** &nbsp; {scope_badge} &nbsp; "
                f"切片 `#{src['chunk_index']}` &nbsp; | &nbsp; {score_desc}"
            )
            st.caption(f"相对路径：`{src.get('rel_path', '')}`")
            st.code(src["content"], language="markdown")
            if idx < len(sources):
                st.divider()


def _render_tool_trace_expander(tool_trace: list[dict[str, Any]]) -> None:
    """在 Agent 触发工具调用时，展示可折叠的 Function Calling 执行轨迹。"""
    if not tool_trace:
        return
    with st.expander(f"🛠️ Agent 工具调用轨迹（共 {len(tool_trace)} 步）", expanded=False):
        for idx, step in enumerate(tool_trace, start=1):
            status_icon = "✅" if step.get("ok") else "⚠️"
            tool_name = step.get("tool", "unknown")
            args_str = json.dumps(step.get("args", {}), ensure_ascii=False)
            st.markdown(f"**Step {idx}** {status_icon} `{tool_name}`")
            st.code(args_str, language="json")
            if step.get("error"):
                st.caption(f"反馈：{step['error']}")


def _render_pending_action_card(engine: RAGEngine) -> None:
    """
    渲染 Human-in-the-loop 人工确认卡片：
    展示修改前后 Diff 对比、支持确认前手动微调，仅在用户点击「确认写入」后才落盘并增量更新索引。
    """
    proposal: PendingNoteAction | None = st.session_state.get("pending_action")
    if proposal is None:
        return

    action_badges = {
        "append": "➕ 追加内容",
        "create": "🆕 新建笔记",
        "replace": "✏️ 局部修改",
    }
    action_label = action_badges.get(proposal.action, proposal.action)
    scope_badge = "🔒 `private`" if proposal.scope == "private" else "🟢 `public`"

    with st.container(border=True):
        st.subheader("📝 待人工确认的笔记写入提案（Human-in-the-loop）")
        st.markdown(
            f"**操作类型**：`{action_label}` &nbsp;|&nbsp; "
            f"**目标路径**：`{proposal.rel_path}` &nbsp;|&nbsp; "
            f"**隐私范围**：{scope_badge}"
        )
        st.info(f"**变更摘要**：{proposal.summary}")

        tab_diff, tab_preview = st.tabs(["📄 变更对比 (Diff)", "👁️ 写入后完整预览（可手动微调）"])
        with tab_diff:
            st.code(proposal.diff_text, language="diff")
        with tab_preview:
            edited_content = st.text_area(
                "确认前可按需微调最终写入内容（默认与右侧 Diff 一致）：",
                value=proposal.after_content,
                height=260,
                key=f"proposal_editor_{proposal.proposal_id}",
            )

        col_confirm, col_cancel = st.columns(2)
        with col_confirm:
            if st.button(
                "✅ 确认写入并增量更新索引",
                type="primary",
                use_container_width=True,
                key=f"confirm_{proposal.proposal_id}",
            ):
                with st.spinner(f"正在写入 {proposal.rel_path} 并执行单文档增量向量化..."):
                    try:
                        res = apply_note_action(
                            proposal=proposal,
                            override_content=edited_content,
                        )
                        engine.reload()
                        st.session_state.pending_action = None
                        receipt = (
                            f"✅ **已确认写入并完成增量索引更新！**\n\n"
                            f"- **文件**：`{res['rel_path']}`（范围：`{res['scope']}`）\n"
                            f"- **增量索引**：清理旧切片 `{res['removed_chunks']}` 条 → "
                            f"写入新切片 `{res['added_chunks']}` 条（耗时 `{res['elapsed_seconds']}s`）\n"
                            f"- 现在你可以直接围绕刚刚写入的内容进行提问验证。"
                        )
                        st.session_state.messages.append(
                            {"role": "assistant", "content": receipt}
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"❌ 写入或增量更新索引失败：{exc}")

        with col_cancel:
            if st.button(
                "❌ 取消本次修改",
                use_container_width=True,
                key=f"cancel_{proposal.proposal_id}",
            ):
                canceled_path = proposal.rel_path
                st.session_state.pending_action = None
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": f"已取消对 `{canceled_path}` 的修改，本地文件与向量库未做任何变动。",
                    }
                )
                st.rerun()


def _save_uploaded_files(uploaded_files: list[Any], target_scope: str) -> list[str]:
    """将用户上传的文件安全写入 docs/public/ 或 docs/private/ 目录。"""
    target_dir = Path(DEFAULT_DOCS_DIR) / target_scope
    target_dir.mkdir(parents=True, exist_ok=True)

    saved_names: list[str] = []
    for up_file in uploaded_files:
        # 仅保留纯文件名，防范路径穿越风险
        safe_name = Path(up_file.name).name
        dest_path = target_dir / safe_name
        dest_path.write_bytes(up_file.getbuffer())
        saved_names.append(safe_name)
    return saved_names


def _init_session_state() -> None:
    """初始化多轮对话历史、快捷提问及待确认提案状态。"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    if "pending_action" not in st.session_state:
        st.session_state.pending_action = None


def main() -> None:
    _init_session_state()
    engine = get_rag_engine()
    agent = NoteAgent(engine=engine)

    # =========================================================
    # 左侧边栏：交互模式、检索配置、隐私范围隔离、文档上传与重建索引
    # =========================================================
    with st.sidebar:
        st.title("⚙️ 知识库控制台")

        # 1. 知识库状态概览
        kb_stats = engine.get_kb_stats()
        st.subheader("📊 向量库状态")
        if kb_stats["total_chunks"] > 0:
            c1, c2, c3 = st.columns(3)
            c1.metric("总切片", kb_stats["total_chunks"])
            c2.metric("public", kb_stats["public_chunks"])
            c3.metric("private", kb_stats["private_chunks"])
        else:
            st.warning("知识库尚未构建或为空，请点击下方「一键重建知识库」。")

        st.divider()

        # 2. 交互模式选择（RAG vs Agent）
        st.subheader("🤖 交互模式")
        interaction_label = st.radio(
            "选择助手能力",
            options=[
                "🤖 Agent 模式（问答 + 对话增改笔记）",
                "📖 纯只读 RAG 问答",
            ],
            index=0,
            help=(
                "Agent 模式接入了 Function Calling，可直接用自然语言指挥新增/追加/修改笔记，"
                "修改前会弹出 Diff 预览与人工确认按钮；确认后自动单文档增量更新向量库。"
            ),
        )
        use_agent_mode = "Agent" in interaction_label

        st.divider()

        # 3. 检索参数配置
        st.subheader("🔍 检索设置")
        mode_label = st.radio(
            "检索模式",
            options=["向量 + BM25 混合检索", "纯向量检索"],
            index=0,
            help="混合检索结合语义向量与 BM25 关键词匹配（RRF 融合），对 408 专有名词更友好。",
        )
        retrieval_mode = "hybrid" if "混合" in mode_label else "vector"

        scope_label = st.radio(
            "检索与读写范围（隐私隔离）",
            options=["全部 (public + private)", "仅公开笔记 (public)", "仅私密文档 (private)"],
            index=0,
            help="通过 Chroma 元数据 scope 过滤，并同时约束 Agent 可读写的目录边界。",
        )
        if "仅公开" in scope_label:
            retrieval_scope = "public"
        elif "仅私密" in scope_label:
            retrieval_scope = "private"
        else:
            retrieval_scope = "all"

        top_k = st.slider(
            "返回参考片段数 (Top-K)",
            min_value=1,
            max_value=8,
            value=3,
            step=1,
        )

        st.divider()

        # 4. 上传新文档
        st.subheader("📤 上传新文档")
        upload_scope_label = st.radio(
            "存入目录",
            options=["docs/public（可公开笔记）", "docs/private（仅本地隐私）"],
            index=0,
            horizontal=False,
        )
        upload_scope = "private" if "private" in upload_scope_label else "public"

        uploaded_files = st.file_uploader(
            "支持 .md / .txt / .pdf",
            type=["md", "txt", "pdf"],
            accept_multiple_files=True,
        )

        if st.button("💾 保存上传文档", use_container_width=True, disabled=not uploaded_files):
            saved = _save_uploaded_files(uploaded_files, upload_scope)
            st.success(
                f"已保存 {len(saved)} 个文件至 `docs/{upload_scope}/`：\n"
                + "、".join(saved)
                + "\n\n请点击下方「一键重建知识库」使其生效。"
            )

        st.divider()

        # 5. 一键全量重建知识库
        st.subheader("🔄 索引管理")
        if st.button("🚀 一键全量重建知识库", type="primary", use_container_width=True):
            with st.spinner("正在解析全部文档、切分文本并写入 Chroma 向量库，请稍候..."):
                try:
                    stats = build_knowledge_base()
                    engine.reload()
                    st.success(
                        f"重建成功！解析 **{stats['total_files']}** 篇文档 "
                        f"（public: {stats['public_files']}, private: {stats['private_files']}），"
                        f"生成 **{stats['total_chunks']}** 个切片，耗时 {stats['elapsed_seconds']}s。"
                    )
                    if stats["failed_files"]:
                        st.warning(f"有 {len(stats['failed_files'])} 个文件解析失败，请检查文件格式。")
                    st.rerun()
                except Exception as exc:
                    st.error(f"重建知识库失败：{exc}")

        if st.button("🧹 清空对话历史", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_action = None
            st.rerun()

    # =========================================================
    # 右侧主界面：多轮对话区、引用来源展示与人工确认卡片
    # =========================================================
    st.title("📚 RAG 个人知识库问答系统")
    st.caption(
        f"交互模式：**{'🤖 Agent 读写' if use_agent_mode else '📖 纯只读 RAG'}** &nbsp;|&nbsp; "
        f"检索模式：**{mode_label}** &nbsp;|&nbsp; "
        f"范围：**{scope_label}** &nbsp;|&nbsp; "
        f"Top-K：**{top_k}** &nbsp;|&nbsp; "
        f"LLM：**{engine.llm_model}**"
    )

    # 快捷示例问题按钮（涵盖 408 问答、防幻觉测试、Agent 写入演示）
    with st.expander(
        "💡 示例指令与 408 问答（点击直接体验）",
        expanded=len(st.session_state.messages) == 0,
    ):
        sample_questions = [
            "死锁的四个必要条件是什么？",
            "TLB快表未命中时需要访存几次？",
            "PV操作中互斥信号量与同步信号量的初值有什么区别？",
            "Transformer 的多头注意力机制原理是什么？（测试防幻觉拒答）",
            "帮我在 public 目录新建一篇《04_计算机网络_TCP三次握手.md》，简明记录三次握手流程与为什么不能两次握手。",
            "帮我查看 private 里的 my_profile.md，并在末尾追加一条今日复习记录：已完成死锁与 TLB 核心考点复盘。",
        ]
        cols = st.columns(2)
        for i, q in enumerate(sample_questions):
            if cols[i % 2].button(q, key=f"sample_q_{i}", use_container_width=True):
                st.session_state.pending_question = q

    # 渲染历史多轮对话
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("tool_trace"):
                    _render_tool_trace_expander(msg["tool_trace"])
                if "sources" in msg:
                    _render_sources_expander(msg["sources"])

    # 若存在待确认的 Agent 写笔记提案，在对话区底部渲染人工确认卡片
    _render_pending_action_card(engine)

    # 接收用户输入（支持输入框输入或点击上方快捷按钮）
    placeholder_text = (
        "提问知识库内容，或直接指挥我增改笔记（如：把今日错题/训练记录追加到 private 笔记）..."
        if use_agent_mode
        else "请输入你的问题（纯只读模式，严格基于本地知识库作答）..."
    )
    chat_input_text = st.chat_input(placeholder_text)
    user_query = chat_input_text or st.session_state.pending_question
    st.session_state.pending_question = None

    if user_query:
        # 新提问到来时清除旧的未处理提案，避免混淆
        st.session_state.pending_action = None

        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            if not use_agent_mode and not engine.is_ready():
                warn_msg = "当前知识库为空，请先点击左侧边栏的「🚀 一键全量重建知识库」按钮构建索引。"
                st.warning(warn_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": warn_msg, "sources": []}
                )
            else:
                spinner_text = (
                    "Agent 正在检索知识库并规划工具调用..."
                    if use_agent_mode
                    else "正在检索知识库并生成回答..."
                )
                with st.spinner(spinner_text):
                    try:
                        history_for_llm = [
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state.messages[:-1]
                        ]
                        if use_agent_mode:
                            agent_resp = agent.chat(
                                query=user_query,
                                mode=retrieval_mode,
                                top_k=top_k,
                                scope=retrieval_scope,
                                chat_history=history_for_llm,
                            )
                            serialized_sources = _serialize_sources(agent_resp.sources)
                            st.markdown(agent_resp.answer)
                            if agent_resp.tool_trace:
                                _render_tool_trace_expander(agent_resp.tool_trace)
                            if agent_resp.pending_action is None:
                                _render_sources_expander(serialized_sources)

                            msg_record: dict[str, Any] = {
                                "role": "assistant",
                                "content": agent_resp.answer,
                                "tool_trace": agent_resp.tool_trace,
                            }
                            if agent_resp.pending_action is None:
                                msg_record["sources"] = serialized_sources
                            st.session_state.messages.append(msg_record)

                            if agent_resp.pending_action is not None:
                                st.session_state.pending_action = agent_resp.pending_action
                                st.rerun()
                        else:
                            resp = engine.answer(
                                query=user_query,
                                mode=retrieval_mode,
                                top_k=top_k,
                                scope=retrieval_scope,
                                chat_history=history_for_llm,
                            )
                            serialized_sources = _serialize_sources(resp.sources)
                            st.markdown(resp.answer)
                            _render_sources_expander(serialized_sources)
                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": resp.answer,
                                    "sources": serialized_sources,
                                }
                            )
                    except Exception as exc:
                        err_msg = f"❌ 调用检索或大模型失败：{exc}"
                        st.error(err_msg)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": err_msg, "sources": []}
                        )


if __name__ == "__main__":
    main()
