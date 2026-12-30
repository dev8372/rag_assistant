"""
app.py - 基于 Streamlit 的轻量级 RAG 个人知识库问答系统 Web 界面
================================================================
界面功能：
1. 左侧边栏：
   - 知识库实时切片统计（总计 / public / private）
   - 检索模式切换：向量 + BM25 混合检索 / 纯向量检索
   - 检索范围隔离：全部 / 仅 public / 仅 private
   - 文档上传管理：支持上传 .md / .txt / .pdf 并指定存入 docs/public/ 或 docs/private/
   - 一键重建知识库：调用 ingest.build_knowledge_base() 重建 Chroma 索引并热重载引擎
2. 右侧主界面：
   - 多轮对话交互区
   - 每条回答下方附带可折叠「引用来源原文」，展示文件名、public/private 标签、得分明细与原文片段

启动方式：
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from ingest import DEFAULT_DOCS_DIR, build_knowledge_base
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
    """初始化多轮对话历史与快捷提问状态。"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def main() -> None:
    _init_session_state()
    engine = get_rag_engine()

    # =========================================================
    # 左侧边栏：检索配置、隐私范围隔离、文档上传与重建索引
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

        # 2. 检索参数配置
        st.subheader("🔍 检索设置")
        mode_label = st.radio(
            "检索模式",
            options=["向量 + BM25 混合检索", "纯向量检索"],
            index=0,
            help="混合检索结合语义向量与 BM25 关键词匹配（RRF 融合），对 408 专有名词更友好。",
        )
        retrieval_mode = "hybrid" if "混合" in mode_label else "vector"

        scope_label = st.radio(
            "检索范围（隐私隔离）",
            options=["全部 (public + private)", "仅公开笔记 (public)", "仅私密文档 (private)"],
            index=0,
            help="通过 Chroma 元数据 scope 过滤，演示或对外分享时可一键锁定为仅 public。",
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

        # 3. 上传新文档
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

        # 4. 一键重建知识库
        st.subheader("🔄 索引管理")
        if st.button("🚀 一键重建知识库", type="primary", use_container_width=True):
            with st.spinner("正在解析文档、切分文本并写入 Chroma 向量库，请稍候..."):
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
            st.rerun()

    # =========================================================
    # 右侧主界面：多轮对话区与引用来源展示
    # =========================================================
    st.title("📚 RAG 个人知识库问答系统")
    st.caption(
        f"当前模式：**{mode_label}** &nbsp;|&nbsp; "
        f"检索范围：**{scope_label}** &nbsp;|&nbsp; "
        f"Top-K：**{top_k}** &nbsp;|&nbsp; "
        f"LLM：**{engine.llm_model}**"
    )

    # 快捷示例问题按钮（方便演示与复试现场展示）
    with st.expander("💡 408 示例问题（点击直接提问）", expanded=len(st.session_state.messages) == 0):
        sample_questions = [
            "死锁的四个必要条件是什么？",
            "TLB快表未命中时需要访存几次？",
            "PV操作中互斥信号量与同步信号量的初值有什么区别？",
            "循环队列判满条件和元素个数公式是什么？",
            "Transformer 的多头注意力机制原理是什么？（测试防幻觉拒答）",
        ]
        cols = st.columns(2)
        for i, q in enumerate(sample_questions):
            if cols[i % 2].button(q, key=f"sample_q_{i}", use_container_width=True):
                st.session_state.pending_question = q

    # 渲染历史多轮对话
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                _render_sources_expander(msg["sources"])

    # 接收用户输入（支持输入框输入或点击上方快捷按钮）
    chat_input_text = st.chat_input("请输入你的问题（严格基于本地知识库作答）...")
    user_query = chat_input_text or st.session_state.pending_question
    st.session_state.pending_question = None

    if user_query:
        # 展示并记录用户提问
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # 生成助手回答
        with st.chat_message("assistant"):
            if not engine.is_ready():
                warn_msg = "当前知识库为空，请先点击左侧边栏的「🚀 一键重建知识库」按钮构建索引。"
                st.warning(warn_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": warn_msg, "sources": []}
                )
            else:
                with st.spinner("正在检索知识库并生成回答..."):
                    try:
                        # 传入此前历史（不含本轮刚追加的 user 消息）
                        history_for_llm = [
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state.messages[:-1]
                        ]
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
