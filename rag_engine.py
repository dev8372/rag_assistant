"""
rag_engine.py - RAG 核心检索引擎与防幻觉生成模块
================================================================
核心功能（在线问答阶段 / Online Retrieval & Generation Pipeline）：
1. 读取 .env 配置，通过 OpenAI 兼容协议无缝对接 DeepSeek / Qwen API / 本地 Ollama。
2. 支持两种可切换检索模式：
   - 纯向量检索（Dense Retrieval）：基于 BAAI/bge-small-zh-v1.5 + Chroma 余弦相似度。
   - 向量 + BM25 混合检索（Hybrid Retrieval）：语义向量 + 中文分词 BM25Okapi + RRF 倒数排名融合。
3. 支持按隐私范围（all / public / private）进行元数据过滤。
4. 内置严格防幻觉 Prompt：仅基于参考片段作答、自然标注出处、无依据时明确拒答“知识库中未提及”。
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import jieba
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

from ingest import (
    BASE_DIR,
    COLLECTION_NAME,
    DEFAULT_CHROMA_DIR,
    DEFAULT_EMBEDDING_MODEL,
    get_embedding_model,
)

# 静默 jieba 启动时的控制台词典加载日志
jieba.setLogLevel(logging.WARNING)

# 加载 .env 配置
load_dotenv(BASE_DIR / ".env")

# BGE 中文检索模型官方推荐的 Query 侧指令前缀（仅用于查询编码，文档入库时不加）
BGE_ZH_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

# 常见中文疑问虚词与停用词（用于提升 BM25 对专有名词与核心实词的区分度）
STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "或", "及", "着", "过", "把", "被",
    "让", "给", "对", "于", "从", "向", "以", "为", "之", "而", "且", "但",
    "吗", "呢", "啊", "呀", "吧", "嘛", "么", "什么", "哪些", "怎么", "如何",
    "为什么", "是否", "请问", "一下", "一个", "一种", "可以", "能够", "需要",
    "有什么", "区别", "分别", "主要", "常见", "问题", "意思", "介绍",
}

# 防幻觉系统提示词（System Prompt）
ANTI_HALLUCINATION_SYSTEM_PROMPT = """你是一个严谨、克制的个人知识库问答助手。请严格遵守以下规则回答用户问题：

1. 【严格忠于原文】你必须**完全且仅基于**用户消息中提供的【参考知识片段】来回答问题。严禁使用你自身预训练记忆中的外部知识进行补充、延伸、推测或编造。
2. 【自然引用来源】回答时请在关键事实后自然注明信息来源文件名，例如“（来源：03_操作系统_进程死锁与PV操作.md）”。如果综合了多条片段，请分别标注对应来源。
3. 【严格防幻觉拒答】如果【参考知识片段】为空，或者其中的内容不足以回答用户的核心问题，请**直接且明确地回复：“知识库中未提及。”**，禁止强行作答、猜测或编造细节。
4. 【清晰表达】在忠实于参考原文的前提下，尽量条理清晰、分点作答，保留原文中的关键术语、公式或数值。
"""


@dataclass
class RetrievedChunk:
    """检索命中的单个文本切片及其得分明细。"""

    chunk_id: str
    content: str
    file_name: str
    rel_path: str
    scope: str  # "public" 或 "private"
    chunk_index: int
    score: float  # 主排序得分（纯向量模式为余弦相似度；混合模式为 RRF 融合得分）
    vector_score: float = 0.0  # 向量余弦相似度（范围约 0~1）
    bm25_score: float = 0.0  # BM25 关键词相关性得分（>= 0）
    retrieval_mode: str = "hybrid"


@dataclass
class RAGResponse:
    """RAG 单次问答的完整返回结果（包含答案文本与可溯源参考片段）。"""

    answer: str
    sources: list[RetrievedChunk]
    mode: str
    scope: str
    model: str


def tokenize_for_bm25(text: str) -> list[str]:
    """
    面向中文 + 408 专业术语的 BM25 分词器。

    设计思路（面试常考：为什么中文 BM25 需要专门分词？）：
    - 英文可按空格切分，但中文词与词之间无空格，必须依赖分词器（如 jieba）。
    - 计算机专业笔记中大量夹杂英文缩写、公式与数字（如 TLB、PV、FCFS、SJF、BST、01、10、O(1)），
      因此除 jieba 搜索模式分词外，额外用正则提取字母数字标识符并统一小写，增强专有名词精确匹配。
    """
    lowered = text.lower()
    raw_tokens = jieba.lcut_for_search(lowered)

    tokens: list[str] = []
    for tok in raw_tokens:
        tok = tok.strip()
        if not tok or tok in STOPWORDS:
            continue
        # 过滤纯标点/符号，仅保留含中文、字母或数字的有效词元
        if re.search(r"[\u4e00-\u9fff0-9a-z]", tok):
            tokens.append(tok)

    # 补充提取英文/数字专有缩写（如 tlb、pv、mutex、maxsize、01、10）
    alnum_terms = re.findall(r"[a-z][a-z0-9_]*|\b[01]{2}\b", lowered)
    for term in alnum_terms:
        if term not in STOPWORDS:
            tokens.append(term)

    return tokens


class RAGEngine:
    """轻量级 RAG 核心引擎：封装 Chroma 向量检索、BM25 混合检索与 LLM 防幻觉生成。"""

    def __init__(
        self,
        chroma_dir: Path | str = DEFAULT_CHROMA_DIR,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        llm_api_key: str | None = None,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
    ) -> None:
        self.chroma_dir = Path(chroma_dir)
        self.embedding_model_name = embedding_model_name

        # 优先使用显式传参，其次读取 .env 环境变量
        self.llm_api_key = llm_api_key if llm_api_key is not None else os.getenv("LLM_API_KEY", "")
        self.llm_base_url = llm_base_url if llm_base_url is not None else os.getenv("LLM_BASE_URL", "")
        self.llm_model = llm_model if llm_model is not None else os.getenv("LLM_MODEL", "deepseek-chat")

        self._chroma_client: Any = None
        self._collection: Any = None
        self._llm_client: OpenAI | None = None

        # 按 scope 缓存文档切片与 BM25 索引，避免每次提问都全量重建 BM25
        self._scope_docs_cache: dict[str, list[dict[str, Any]]] = {}
        self._bm25_cache: dict[str, BM25Okapi | None] = {}

        self._connect_chroma()

    def _connect_chroma(self) -> None:
        """连接本地持久化 Chroma 数据库并获取目标 Collection（不存在时设为 None）。"""
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._chroma_client = chromadb.PersistentClient(path=str(self.chroma_dir))
        existing_names = [
            col.name if hasattr(col, "name") else str(col)
            for col in self._chroma_client.list_collections()
        ]
        if COLLECTION_NAME in existing_names:
            self._collection = self._chroma_client.get_collection(name=COLLECTION_NAME)
        else:
            self._collection = None

    def reload(self) -> None:
        """
        在前端点击「一键重建知识库」后调用，重新连接 Chroma 并清空内存中的 BM25 缓存。
        """
        self._scope_docs_cache.clear()
        self._bm25_cache.clear()
        self._connect_chroma()

    def is_ready(self) -> bool:
        """判断知识库是否已完成建库且至少包含 1 个文本切片。"""
        if self._collection is None:
            return False
        try:
            return self._collection.count() > 0
        except Exception:
            return False

    def get_kb_stats(self) -> dict[str, int]:
        """获取当前向量库中的切片统计信息（总数、public 数、private 数）。"""
        if not self.is_ready():
            return {"total_chunks": 0, "public_chunks": 0, "private_chunks": 0}

        all_docs = self._get_docs_by_scope("all")
        public_cnt = sum(1 for d in all_docs if d["metadata"].get("scope") == "public")
        private_cnt = sum(1 for d in all_docs if d["metadata"].get("scope") == "private")
        return {
            "total_chunks": len(all_docs),
            "public_chunks": public_cnt,
            "private_chunks": private_cnt,
        }

    def _get_docs_by_scope(self, scope: str = "all") -> list[dict[str, Any]]:
        """获取指定 scope（all / public / private）下的全部切片并做内存缓存。"""
        if scope in self._scope_docs_cache:
            return self._scope_docs_cache[scope]

        if not self.is_ready():
            return []

        where_filter = None if scope == "all" else {"scope": scope}
        result = self._collection.get(
            where=where_filter,
            include=["documents", "metadatas"],
        )

        ids = result.get("ids") or []
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []

        records: list[dict[str, Any]] = []
        for cid, doc, meta in zip(ids, documents, metadatas):
            records.append(
                {
                    "id": cid,
                    "content": doc or "",
                    "metadata": meta or {},
                }
            )

        self._scope_docs_cache[scope] = records
        return records

    def _get_bm25_index(self, scope: str = "all") -> tuple[BM25Okapi | None, list[dict[str, Any]]]:
        """获取（或懒构建）指定 scope 的 BM25Okapi 索引。"""
        records = self._get_docs_by_scope(scope)
        if not records:
            return None, []

        if scope not in self._bm25_cache:
            tokenized_corpus = [tokenize_for_bm25(rec["content"]) for rec in records]
            # 防止所有文档分词后均为空列表导致 BM25 初始化除零异常
            if any(len(tokens) > 0 for tokens in tokenized_corpus):
                self._bm25_cache[scope] = BM25Okapi(tokenized_corpus)
            else:
                self._bm25_cache[scope] = None

        return self._bm25_cache[scope], records

    def _encode_query(self, query: str) -> list[float]:
        """将用户问题编码为 L2 归一化查询向量。"""
        model = get_embedding_model(self.embedding_model_name)
        text_to_encode = query
        if "bge" in self.embedding_model_name.lower() and "zh" in self.embedding_model_name.lower():
            text_to_encode = f"{BGE_ZH_QUERY_INSTRUCTION}{query}"

        embedding = model.encode(
            text_to_encode,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    @staticmethod
    def _build_chunk(
        chunk_id: str,
        content: str,
        metadata: dict[str, Any],
        score: float,
        vector_score: float,
        bm25_score: float,
        mode: str,
    ) -> RetrievedChunk:
        """辅助构造标准化的 RetrievedChunk 对象。"""
        return RetrievedChunk(
            chunk_id=chunk_id,
            content=content,
            file_name=str(metadata.get("file_name", "unknown")),
            rel_path=str(metadata.get("rel_path", "")),
            scope=str(metadata.get("scope", "public")),
            chunk_index=int(metadata.get("chunk_index", 0)),
            score=round(float(score), 4),
            vector_score=round(float(vector_score), 4),
            bm25_score=round(float(bm25_score), 4),
            retrieval_mode=mode,
        )

    def vector_search(
        self,
        query: str,
        top_k: int = 3,
        scope: str = "all",
    ) -> list[RetrievedChunk]:
        """
        模式 1：纯向量检索（Dense Vector Retrieval）。

        原理：
        - 将查询转换为语义向量，在 Chroma HNSW 索引中按余弦距离检索最近邻。
        - 余弦相似度 = 1 - 余弦距离（值越大表示语义越相似）。
        """
        if not query.strip() or not self.is_ready():
            return []

        records = self._get_docs_by_scope(scope)
        if not records:
            return []

        actual_k = min(top_k, len(records))
        query_embedding = self._encode_query(query)
        where_filter = None if scope == "all" else {"scope": scope}

        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=actual_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            # Chroma 余弦距离范围 [0, 2]，转换回余弦相似度并截断下界为 0
            sim_score = max(0.0, 1.0 - float(dist))
            results.append(
                self._build_chunk(
                    chunk_id=cid,
                    content=doc or "",
                    metadata=meta or {},
                    score=sim_score,
                    vector_score=sim_score,
                    bm25_score=0.0,
                    mode="vector",
                )
            )

        return results

    def bm25_search(
        self,
        query: str,
        top_k: int = 10,
        scope: str = "all",
    ) -> list[RetrievedChunk]:
        """
        稀疏关键词检索（BM25Okapi）。
        优势：对专有名词（如 TLB、PV、FCFS、01/10 溢出符号位、精确公式）具有极强的字面匹配能力。
        """
        if not query.strip() or not self.is_ready():
            return []

        bm25_index, records = self._get_bm25_index(scope)
        if bm25_index is None or not records:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        scores = bm25_index.get_scores(query_tokens)
        scored_pairs = [
            (rec, float(sc))
            for rec, sc in zip(records, scores)
            if float(sc) > 0.0  # 仅保留真正命中关键词的切片，避免 0 分噪声污染排序
        ]
        scored_pairs.sort(key=lambda item: item[1], reverse=True)

        results: list[RetrievedChunk] = []
        for rec, bm25_sc in scored_pairs[:top_k]:
            results.append(
                self._build_chunk(
                    chunk_id=rec["id"],
                    content=rec["content"],
                    metadata=rec["metadata"],
                    score=bm25_sc,
                    vector_score=0.0,
                    bm25_score=bm25_sc,
                    mode="bm25",
                )
            )
        return results

    def hybrid_search(
        self,
        query: str,
        top_k: int = 3,
        scope: str = "all",
        vector_weight: float = 0.5,
        bm25_weight: float = 0.5,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """
        模式 2：向量 + BM25 混合检索（Hybrid Retrieval with RRF）。

        为什么使用 RRF（Reciprocal Rank Fusion，倒数排名融合）？（面试核心加分点）
        - 向量余弦相似度（范围 0~1）与 BM25 得分（无上界，可能为 0~20+）量纲完全不同，
          直接加权求和容易被某一侧的尺度主导。
        - RRF 只依赖各路召回的**排名位次**进行融合：
              RRF(d) = w_vec / (k + rank_vec(d)) + w_bm25 / (k + rank_bm25(d))
          既不需要繁琐的分数校准，又能同时兼顾“语义泛化”（向量）与“专有名词精确命中”（BM25）。
        """
        if not query.strip() or not self.is_ready():
            return []

        records = self._get_docs_by_scope(scope)
        if not records:
            return []

        # 适当放大候选集规模，确保双路召回有充分交集参与重排
        candidate_k = min(max(top_k * 4, 12), len(records))
        vec_results = self.vector_search(query=query, top_k=candidate_k, scope=scope)
        bm25_results = self.bm25_search(query=query, top_k=candidate_k, scope=scope)

        # 按 chunk_id 聚合双路召回结果与 RRF 得分
        fused: dict[str, dict[str, Any]] = {}

        for rank, item in enumerate(vec_results, start=1):
            entry = fused.setdefault(
                item.chunk_id,
                {
                    "chunk": item,
                    "rrf_score": 0.0,
                    "vector_score": 0.0,
                    "bm25_score": 0.0,
                },
            )
            entry["rrf_score"] += vector_weight / (rrf_k + rank)
            entry["vector_score"] = item.vector_score

        for rank, item in enumerate(bm25_results, start=1):
            entry = fused.setdefault(
                item.chunk_id,
                {
                    "chunk": item,
                    "rrf_score": 0.0,
                    "vector_score": 0.0,
                    "bm25_score": 0.0,
                },
            )
            entry["rrf_score"] += bm25_weight / (rrf_k + rank)
            entry["bm25_score"] = item.bm25_score

        # 按 RRF 融合分降序排列；同分时优先向量相似度更高者
        ranked = sorted(
            fused.values(),
            key=lambda x: (x["rrf_score"], x["vector_score"], x["bm25_score"]),
            reverse=True,
        )

        final_results: list[RetrievedChunk] = []
        for entry in ranked[:top_k]:
            base_chunk: RetrievedChunk = entry["chunk"]
            final_results.append(
                RetrievedChunk(
                    chunk_id=base_chunk.chunk_id,
                    content=base_chunk.content,
                    file_name=base_chunk.file_name,
                    rel_path=base_chunk.rel_path,
                    scope=base_chunk.scope,
                    chunk_index=base_chunk.chunk_index,
                    score=round(entry["rrf_score"], 5),
                    vector_score=round(entry["vector_score"], 4),
                    bm25_score=round(entry["bm25_score"], 4),
                    retrieval_mode="hybrid",
                )
            )
        return final_results

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 3,
        scope: str = "all",
    ) -> list[RetrievedChunk]:
        """
        统一检索入口，支持动态切换检索模式与隐私范围。

        Args:
            query: 用户提问文本
            mode: "vector"（纯向量）或 "hybrid"（向量 + BM25 混合）
            top_k: 返回最相关的片段数量（默认 3）
            scope: "all"（全部）/ "public"（仅公开）/ "private"（仅私密）
        """
        if scope not in {"all", "public", "private"}:
            raise ValueError(f"不支持的检索范围 scope={scope}，可选：all / public / private")

        if mode == "vector":
            return self.vector_search(query=query, top_k=top_k, scope=scope)
        if mode == "hybrid":
            return self.hybrid_search(query=query, top_k=top_k, scope=scope)
        raise ValueError(f"不支持的检索模式 mode={mode}，可选：vector / hybrid")

    def _get_llm_client(self) -> OpenAI:
        """懒加载 OpenAI 兼容客户端（支持 DeepSeek / Qwen / Ollama）。"""
        if self._llm_client is not None:
            return self._llm_client

        # 重新尝试读取最新环境变量（便于用户在启动后补齐 .env）
        load_dotenv(BASE_DIR / ".env", override=False)
        api_key = self.llm_api_key or os.getenv("LLM_API_KEY", "")
        base_url = self.llm_base_url or os.getenv("LLM_BASE_URL", "")

        if not api_key or api_key == "your_api_key_here":
            raise RuntimeError(
                "未检测到有效的 LLM_API_KEY！请复制 .env.example 为 .env，"
                "并填入真实的 DeepSeek / Qwen API Key（若使用本地 Ollama 可填写 ollama）。"
            )
        if not base_url:
            raise RuntimeError(
                "未检测到有效的 LLM_BASE_URL！请在 .env 中配置 OpenAI 兼容接口地址。"
            )

        self._llm_client = OpenAI(api_key=api_key, base_url=base_url)
        return self._llm_client

    @staticmethod
    def build_context(chunks: list[RetrievedChunk]) -> str:
        """将检索到的参考切片格式化为结构化上下文，注入 User Prompt。"""
        if not chunks:
            return "（无检索到的参考片段）"

        blocks: list[str] = []
        for idx, ch in enumerate(chunks, start=1):
            header = (
                f"[来源 {idx}] 文件：{ch.file_name} | "
                f"范围：{ch.scope} | 切片编号：#{ch.chunk_index}"
            )
            blocks.append(f"{header}\n{ch.content}")
        return "\n\n---\n\n".join(blocks)

    def answer(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 3,
        scope: str = "all",
        chat_history: list[dict[str, str]] | None = None,
        temperature: float = 0.1,
        min_vector_score: float = 0.25,
    ) -> RAGResponse:
        """
        端到端 RAG 问答：先检索相关切片，再拼装防幻觉 Prompt 调用大模型生成回答。

        双重防幻觉机制：
        1. 检索门槛兜底：若知识库为空，或所有召回片段的向量相似度均极低且 BM25 无命中，
           直接返回“知识库中未提及。”，节省 Token 且杜绝无中生有。
        2. 严格 System Prompt + 低温度（temperature=0.1）：强制模型仅基于参考片段作答并标注出处。
        """
        sources = self.retrieve(query=query, mode=mode, top_k=top_k, scope=scope)

        # 第一重防幻觉：无有效相关切片时直接拒答
        if not sources:
            return RAGResponse(
                answer="知识库中未提及。",
                sources=[],
                mode=mode,
                scope=scope,
                model=self.llm_model,
            )

        max_vec = max(ch.vector_score for ch in sources)
        max_bm25 = max(ch.bm25_score for ch in sources)
        if max_vec < min_vector_score and max_bm25 <= 0.0:
            return RAGResponse(
                answer="知识库中未提及。",
                sources=sources,
                mode=mode,
                scope=scope,
                model=self.llm_model,
            )

        context_text = self.build_context(sources)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": ANTI_HALLUCINATION_SYSTEM_PROMPT}
        ]

        # 仅带入最近 3 轮精简对话历史，维持多轮指代能力同时避免上下文被历史干扰
        if chat_history:
            for msg in chat_history[-6:]:
                role = msg.get("role")
                content = msg.get("content", "")
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})

        user_prompt = (
            f"【参考知识片段】\n{context_text}\n\n"
            f"【用户问题】\n{query}\n\n"
            "请严格依据上述【参考知识片段】作答，并自然注明来源文件名；"
            "若参考片段无法回答该问题，请直接回复“知识库中未提及。”。"
        )
        messages.append({"role": "user", "content": user_prompt})

        client = self._get_llm_client()
        completion = client.chat.completions.create(
            model=self.llm_model,
            messages=messages,
            temperature=temperature,
        )
        answer_text = (completion.choices[0].message.content or "").strip()
        if not answer_text:
            answer_text = "知识库中未提及。"

        return RAGResponse(
            answer=answer_text,
            sources=sources,
            mode=mode,
            scope=scope,
            model=self.llm_model,
        )
