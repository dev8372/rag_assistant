"""
ingest.py - 文档解析、文本切分、向量化与 Chroma 持久化建库模块
================================================================
核心流程（离线索引构建阶段 / Offline Indexing Pipeline）：
1. 递归扫描 docs/ 目录下的 .md / .txt / .pdf 文件（自动区分 public 与 private 范围）。
2. 读取并清洗文档文本，按 chunk_size=400、chunk_overlap=80 的中文语义边界滑动窗口进行切片。
3. 为每个切片附加元数据：文件名、相对路径、scope（public/private）、chunk 编号。
4. 使用中文轻量级向量模型 BAAI/bge-small-zh-v1.5 生成 L2 归一化句向量。
5. 写入本地持久化 Chroma 向量数据库（chroma_db/），距离度量使用余弦距离（cosine）。

使用方式：
    命令行运行：python ingest.py
    前端调用：from ingest import build_knowledge_base
"""

from __future__ import annotations

import argparse
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# =========================================================
# 1. 基础路径与全局默认配置
# 注意：必须在导入 sentence_transformers / huggingface 前执行 load_dotenv()，
# 以便 .env 中的 HF_ENDPOINT（如国内镜像站）能够立即生效。
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_DOCS_DIR = BASE_DIR / os.getenv("DOCS_DIR", "docs")
DEFAULT_CHROMA_DIR = BASE_DIR / os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
COLLECTION_NAME = "rag_knowledge_base"

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}
DEFAULT_CHUNK_SIZE = 400
DEFAULT_CHUNK_OVERLAP = 80

# 模块级 Embedding 模型单例缓存，避免 ingest 与 rag_engine 重复加载模型占用双倍内存
_EMBEDDING_MODEL_CACHE: dict[str, Any] = {}


@dataclass
class DocumentChunk:
    """单个文档切片的数据结构，包含唯一 ID、正文与元数据。"""

    chunk_id: str
    content: str
    file_name: str
    rel_path: str
    scope: str  # "public" 或 "private"
    chunk_index: int

    def to_metadata(self) -> dict[str, Any]:
        """转换为 Chroma 支持的扁平元数据字典。"""
        return {
            "file_name": self.file_name,
            "rel_path": self.rel_path,
            "scope": self.scope,
            "chunk_index": self.chunk_index,
        }


def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """
    获取（或懒加载并缓存）SentenceTransformer 中文 Embedding 模型。

    原理说明（面试高频点）：
    - BAAI/bge-small-zh-v1.5 是智源研究院开源的轻量级中文检索向量模型（512 维，约 95MB），
      在中文语义匹配和专有名词召回上表现优秀，非常适合 CPU 轻量级本地部署。
    - 配合 normalize_embeddings=True 做 L2 归一化后，向量内积等价于余弦相似度。
    """
    if model_name not in _EMBEDDING_MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        _EMBEDDING_MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _EMBEDDING_MODEL_CACHE[model_name]


def _read_text_file(file_path: Path) -> str:
    """读取 .md / .txt 文件，自动兼容 UTF-8、UTF-8-SIG 和 GBK 编码。"""
    for encoding in ("utf-8", "utf-8-sig", "gbk", "gb18030"):
        try:
            return file_path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    # 兜底：忽略极少数非法字节，确保不因单个异常字符中断建库
    return file_path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf_file(file_path: Path) -> str:
    """逐页提取 .pdf 文件中的纯文本内容。"""
    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    pages_text: list[str] = []
    for page in reader.pages:
        extracted = page.extract_text() or ""
        extracted = extracted.strip()
        if extracted:
            pages_text.append(extracted)
    return "\n\n".join(pages_text)


def load_file_content(file_path: Path) -> str:
    """根据文件扩展名分发对应的文本解析器。"""
    suffix = file_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return _read_text_file(file_path)
    if suffix == ".pdf":
        return _read_pdf_file(file_path)
    raise ValueError(f"不支持的文件类型: {suffix}")


def _infer_scope(file_path: Path, docs_dir: Path) -> str:
    """
    根据文件所在目录判定隐私范围（scope）：
    - 位于 docs/private/ 下的任何文件 -> "private"
    - 其余位于 docs/ 下的文件（如 docs/public/）-> "public"
    """
    rel_to_docs = file_path.resolve().relative_to(docs_dir.resolve())
    parts_lower = [part.lower() for part in rel_to_docs.parts]
    if parts_lower and parts_lower[0] == "private":
        return "private"
    return "public"


def discover_documents(docs_dir: Path = DEFAULT_DOCS_DIR) -> list[tuple[Path, str]]:
    """
    递归发现 docs/ 下所有受支持的文档，返回 (文件路径, scope) 列表。
    设计要点：
    - 若 docs/private/ 不存在，不会报错，优雅跳过（便于开源仓库拉取后直接复现）。
    - 忽略以 "." 开头的隐藏文件或目录（如 .DS_Store、.gitkeep）。
    """
    docs_dir = Path(docs_dir)
    if not docs_dir.exists():
        return []

    discovered: list[tuple[Path, str]] = []
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file():
            continue
        # 跳过隐藏文件及隐藏目录下的文件
        rel_parts = path.relative_to(docs_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        scope = _infer_scope(path, docs_dir)
        discovered.append((path, scope))

    return discovered


def split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """
    中文语义边界友好的滑动窗口文本切分器。

    为什么不直接按固定字符数硬切？（面试高频问题）
    1. 固定步长硬切容易在句子、公式或代码块中间截断，破坏语义完整性，导致向量表征偏移。
    2. 本函数在接近 chunk_size 上限时，优先回溯到段落换行（\\n\\n）、单换行（\\n）或中文句末标点
       （。！？；）处切分，同时保留 chunk_overlap=80 字符的上下文重叠，缓解跨切片信息丢失。
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须满足 0 <= chunk_overlap < chunk_size")

    # 统一换行符并压缩连续 3 个以上的空行，去除首尾空白
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if not cleaned:
        return []

    total_len = len(cleaned)
    if total_len <= chunk_size:
        return [cleaned]

    # 按语义完整度从高到低排列的候选切分边界
    preferred_separators = ["\n\n", "\n", "。", "！", "？", "；", ". ", " "]
    chunks: list[str] = []
    start = 0

    while start < total_len:
        # 理想窗口终点
        hard_end = min(start + chunk_size, total_len)

        if hard_end == total_len:
            segment = cleaned[start:hard_end].strip()
            if segment:
                chunks.append(segment)
            break

        # 在窗口后半段寻找最佳语义边界，避免切出过短的碎片
        search_min = start + max(chunk_size // 2, 1)
        best_end = hard_end

        for sep in preferred_separators:
            sep_pos = cleaned.rfind(sep, search_min, hard_end)
            if sep_pos != -1:
                best_end = sep_pos + len(sep)
                break

        segment = cleaned[start:best_end].strip()
        if segment:
            chunks.append(segment)

        # 计算下一段起点：从当前终点回退 chunk_overlap，保证相邻切片有语义重叠
        next_start = max(best_end - chunk_overlap, start + 1)

        # 如果回退点正好落在某行中间，尝试微调到最近的换行/标点后，减少半截句开头
        if next_start < best_end:
            boundary_hint = cleaned.find("\n", next_start, best_end)
            if boundary_hint != -1 and (best_end - (boundary_hint + 1)) >= chunk_overlap // 3:
                next_start = boundary_hint + 1

        # 跳过新起点前导空白字符
        while next_start < total_len and cleaned[next_start].isspace():
            next_start += 1

        start = next_start

    return chunks


def _format_rel_path(file_path: Path, docs_dir: Path) -> str:
    """生成跨平台一致的相对路径字符串（统一使用 '/'）。"""
    resolved_file = file_path.resolve()
    try:
        return resolved_file.relative_to(BASE_DIR.resolve()).as_posix()
    except ValueError:
        return resolved_file.relative_to(docs_dir.resolve()).as_posix()


def build_knowledge_base(
    docs_dir: Path | str = DEFAULT_DOCS_DIR,
    chroma_dir: Path | str = DEFAULT_CHROMA_DIR,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    batch_size: int = 64,
) -> dict[str, Any]:
    """
    一键重建本地 Chroma 向量知识库（可由命令行或 Streamlit 前端直接调用）。

    工作步骤：
    1. 递归扫描 docs/（public 与存在的 private 目录）下所有 .md / .txt / .pdf 文件。
    2. 解析并切分文本，组装带元数据的 DocumentChunk 列表。
    3. 删除并重建 Chroma Collection，避免已删除文档的旧切片残留（脏数据）。
    4. 使用 BAAI/bge-small-zh-v1.5 批量编码并写入持久化目录 chroma_db/。

    Returns:
        包含建库统计信息（文件数、public/private 数量、切片数、耗时、异常列表等）的字典。
    """
    import chromadb

    start_time = time.perf_counter()
    docs_path = Path(docs_dir)
    chroma_path = Path(chroma_dir)
    chroma_path.mkdir(parents=True, exist_ok=True)

    discovered_files = discover_documents(docs_path)
    all_chunks: list[DocumentChunk] = []
    failed_files: list[dict[str, str]] = []
    scope_file_counts = {"public": 0, "private": 0}
    scope_chunk_counts = {"public": 0, "private": 0}

    for file_path, scope in discovered_files:
        try:
            raw_text = load_file_content(file_path)
            text_chunks = split_text(
                raw_text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            if not text_chunks:
                continue

            rel_path = _format_rel_path(file_path, docs_path)
            scope_file_counts[scope] += 1

            for idx, content in enumerate(text_chunks):
                chunk_id = f"{rel_path}::chunk_{idx}"
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        content=content,
                        file_name=file_path.name,
                        rel_path=rel_path,
                        scope=scope,
                        chunk_index=idx,
                    )
                )
                scope_chunk_counts[scope] += 1
        except Exception as exc:
            failed_files.append({"file": str(file_path), "error": str(exc)})

    # 初始化本地持久化 Chroma 客户端
    client = chromadb.PersistentClient(path=str(chroma_path))

    # 重建前先清理旧集合，确保知识库与当前 docs/ 目录严格一致
    existing_names = [
        col.name if hasattr(col, "name") else str(col)
        for col in client.list_collections()
    ]
    if COLLECTION_NAME in existing_names:
        client.delete_collection(name=COLLECTION_NAME)

    # 显式指定 HNSW 索引使用余弦距离（cosine），便于后续将 distance 精确换算为余弦相似度
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    if all_chunks:
        model = get_embedding_model(embedding_model_name)
        texts = [chunk.content for chunk in all_chunks]

        # 文档侧向量化：启用 L2 归一化以匹配余弦相似度计算
        embeddings = model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        # 分批写入 Chroma，避免单次大批量写入触发 SQLite / 参数数量上限
        for offset in range(0, len(all_chunks), batch_size):
            batch_chunks = all_chunks[offset : offset + batch_size]
            batch_embeddings = embeddings[offset : offset + batch_size]
            collection.add(
                ids=[c.chunk_id for c in batch_chunks],
                documents=[c.content for c in batch_chunks],
                embeddings=batch_embeddings,
                metadatas=[c.to_metadata() for c in batch_chunks],
            )

    elapsed = round(time.perf_counter() - start_time, 2)
    return {
        "docs_dir": str(docs_path),
        "chroma_dir": str(chroma_path),
        "embedding_model": embedding_model_name,
        "total_files": scope_file_counts["public"] + scope_file_counts["private"],
        "public_files": scope_file_counts["public"],
        "private_files": scope_file_counts["private"],
        "total_chunks": len(all_chunks),
        "public_chunks": scope_chunk_counts["public"],
        "private_chunks": scope_chunk_counts["private"],
        "failed_files": failed_files,
        "elapsed_seconds": elapsed,
    }


def upsert_document_to_kb(
    file_path: Path | str,
    docs_dir: Path | str = DEFAULT_DOCS_DIR,
    chroma_dir: Path | str = DEFAULT_CHROMA_DIR,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    batch_size: int = 64,
) -> dict[str, Any]:
    """
    单文档增量更新（Upsert）本地 Chroma 向量知识库。

    为什么需要增量更新？（面试常考：知识库动态更新的工程优化）
    - 全量重建时间复杂度为 O(总文档切片数)，当文档增多时每次修改都全量重算开销极大。
    - 本函数先按元数据 `where={"rel_path": rel_path}` 精准删除该文档对应的旧切片，
      再仅对当前被修改/新增的单个文档重新切分并向量化写入，实现亚秒级增量生效。
    """
    import chromadb

    start_time = time.perf_counter()
    target_path = Path(file_path).resolve()
    docs_path = Path(docs_dir).resolve()
    chroma_path = Path(chroma_dir)
    chroma_path.mkdir(parents=True, exist_ok=True)

    if not target_path.exists() or not target_path.is_file():
        raise FileNotFoundError(f"待增量更新的文档不存在: {target_path}")

    scope = _infer_scope(target_path, docs_path)
    rel_path = _format_rel_path(target_path, docs_path)

    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # 1. 查询并删除该文档原有的旧切片，防止残留过期或重复切片
    existing = collection.get(where={"rel_path": rel_path}, include=[])
    old_ids = existing.get("ids") or []
    if old_ids:
        collection.delete(ids=old_ids)

    # 2. 解析并切分最新文档内容
    raw_text = load_file_content(target_path)
    text_chunks = split_text(
        raw_text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    new_chunks: list[DocumentChunk] = [
        DocumentChunk(
            chunk_id=f"{rel_path}::chunk_{idx}",
            content=content,
            file_name=target_path.name,
            rel_path=rel_path,
            scope=scope,
            chunk_index=idx,
        )
        for idx, content in enumerate(text_chunks)
    ]

    # 3. 仅对当前文档的新切片进行向量编码并写入 Chroma
    if new_chunks:
        model = get_embedding_model(embedding_model_name)
        embeddings = model.encode(
            [c.content for c in new_chunks],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        for offset in range(0, len(new_chunks), batch_size):
            batch_chunks = new_chunks[offset : offset + batch_size]
            batch_embeddings = embeddings[offset : offset + batch_size]
            collection.add(
                ids=[c.chunk_id for c in batch_chunks],
                documents=[c.content for c in batch_chunks],
                embeddings=batch_embeddings,
                metadatas=[c.to_metadata() for c in batch_chunks],
            )

    elapsed = round(time.perf_counter() - start_time, 2)
    return {
        "file_name": target_path.name,
        "rel_path": rel_path,
        "scope": scope,
        "removed_chunks": len(old_ids),
        "added_chunks": len(new_chunks),
        "elapsed_seconds": elapsed,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="解析 docs/ 下的文档并构建本地 Chroma 向量知识库"
    )
    parser.add_argument(
        "--docs-dir",
        type=str,
        default=str(DEFAULT_DOCS_DIR),
        help="知识库文档根目录（默认: docs）",
    )
    parser.add_argument(
        "--db-dir",
        type=str,
        default=str(DEFAULT_CHROMA_DIR),
        help="Chroma 向量数据库持久化目录（默认: chroma_db）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_EMBEDDING_MODEL,
        help="中文 Embedding 模型名称（默认: BAAI/bge-small-zh-v1.5）",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="文本切分块大小（默认: 400）",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="相邻文本块重叠大小（默认: 80）",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    print("=" * 60)
    print("🚀 开始构建 RAG 本地向量知识库...")
    print(f"📂 文档目录: {args.docs_dir}")
    print(f"💾 向量库目录: {args.db_dir}")
    print(f"🧠 Embedding 模型: {args.model}")
    print(f"✂️  切分参数: chunk_size={args.chunk_size}, chunk_overlap={args.chunk_overlap}")
    print("=" * 60)

    stats = build_knowledge_base(
        docs_dir=args.docs_dir,
        chroma_dir=args.db_dir,
        embedding_model_name=args.model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    print("\n✅ 知识库构建完成！")
    print(
        f"   - 解析文档总数: {stats['total_files']} "
        f"(public: {stats['public_files']}, private: {stats['private_files']})"
    )
    print(
        f"   - 生成文本切片: {stats['total_chunks']} "
        f"(public: {stats['public_chunks']}, private: {stats['private_chunks']})"
    )
    print(f"   - 耗时: {stats['elapsed_seconds']} 秒")

    if stats["failed_files"]:
        print("\n⚠️ 以下文件解析失败：")
        for item in stats["failed_files"]:
            print(f"   - {item['file']}: {item['error']}")
