"""
evaluate.py - 408 专有名词检索对比实验脚本（纯向量检索 vs 向量 + BM25 混合检索）
================================================================================
实验目的（非常适合考研复试项目答辩展示）：
    使用 5 个预设的 408 计算机专业基础综合高频专有名词问题，在 docs/public/ 公开知识库上，
    定量对比「纯向量检索 (vector)」与「向量 + BM25 混合检索 (hybrid)」的召回效果，
    并输出标准的 Markdown 对比实验表格。

评估指标说明：
    1. Hit@1：Top-1 返回切片是否命中目标文档且包含核心考点关键词。
    2. Hit@3：Top-3 返回切片中是否至少有 1 条命中目标文档与核心关键词。
    3. MRR@3（Mean Reciprocal Rank）：首个命中切片的排名倒数均值（越高说明正确答案排得越靠前）。
    4. Keyword Recall@3：Top-3 切片合集覆盖预期核心关键词的比例。

运行方式：
    python evaluate.py
    python evaluate.py --auto-ingest              # 若尚未建库则自动先构建索引
    python evaluate.py --save eval_report.md      # 额外将 Markdown 报告保存为文件
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ingest import build_knowledge_base
from rag_engine import RAGEngine, RetrievedChunk


@dataclass(frozen=True)
class EvalCase:
    """单条评测用例定义。"""

    case_id: str
    subject: str
    question: str
    expected_file: str
    expected_keywords: list[str]


# 预设 5 个 408 专有名词测试题（与 docs/public/ 中的三篇 408 核心笔记精确对应）
EVAL_CASES: list[EvalCase] = [
    EvalCase(
        case_id="Q1",
        subject="操作系统",
        question="死锁的四个必要条件是什么？",
        expected_file="03_操作系统_进程死锁与PV操作.md",
        expected_keywords=["互斥条件", "不剥夺条件", "请求并保持条件", "循环等待条件"],
    ),
    EvalCase(
        case_id="Q2",
        subject="计算机组成原理",
        question="TLB快表未命中时需要访存几次？",
        expected_file="02_计算机组成原理_存储系统与TLB.md",
        expected_keywords=["TLB", "未命中", "慢表", "2 次访存"],
    ),
    EvalCase(
        case_id="Q3",
        subject="操作系统",
        question="PV操作中互斥信号量与同步信号量的初值有什么区别？",
        expected_file="03_操作系统_进程死锁与PV操作.md",
        expected_keywords=["mutex = 1", "初值为 0", "P(", "V("],
    ),
    EvalCase(
        case_id="Q4",
        subject="数据结构",
        question="循环队列牺牲一个存储单元时，队满条件和元素个数公式是什么？",
        expected_file="01_数据结构_线性表与二叉树核心.md",
        expected_keywords=[
            "(rear + 1) % MaxSize == front",
            "(rear - front + MaxSize) % MaxSize",
        ],
    ),
    EvalCase(
        case_id="Q5",
        subject="计算机组成原理",
        question="双符号位法变形补码如何判断正溢出和负溢出？",
        expected_file="02_计算机组成原理_存储系统与TLB.md",
        expected_keywords=["双符号位", "01", "10", "正溢出", "负溢出"],
    ),
]


def _keyword_match_count(text: str, keywords: list[str]) -> int:
    """大小写不敏感地统计文本中命中的核心关键词数量。"""
    lowered = text.lower()
    return sum(1 for kw in keywords if kw.lower() in lowered)


def _is_chunk_hit(chunk: RetrievedChunk, case: EvalCase) -> bool:
    """
    判定单个检索切片是否视为有效命中：
    - 来源文件名与预期文档一致
    - 切片正文至少命中一半预期核心关键词
    """
    if chunk.file_name != case.expected_file:
        return False
    min_required = max(1, (len(case.expected_keywords) + 1) // 2)
    return _keyword_match_count(chunk.content, case.expected_keywords) >= min_required


def evaluate_single_mode(
    engine: RAGEngine,
    case: EvalCase,
    mode: str,
    top_k: int = 3,
    scope: str = "public",
) -> dict[str, Any]:
    """在指定检索模式下评测单道题目，返回详细指标。"""
    chunks = engine.retrieve(query=case.question, mode=mode, top_k=top_k, scope=scope)

    first_hit_rank: int | None = None
    for rank, ch in enumerate(chunks, start=1):
        if _is_chunk_hit(ch, case):
            first_hit_rank = rank
            break

    hit_at_1 = first_hit_rank == 1
    hit_at_k = first_hit_rank is not None
    rr = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0

    # 计算 Top-K 全部切片合集的关键词覆盖率
    merged_text = "\n".join(ch.content for ch in chunks)
    matched_kw = _keyword_match_count(merged_text, case.expected_keywords)
    kw_recall = matched_kw / len(case.expected_keywords) if case.expected_keywords else 0.0

    top1_desc = "无结果"
    if chunks:
        top1 = chunks[0]
        if mode == "hybrid":
            top1_desc = (
                f"`{top1.file_name}#c{top1.chunk_index}` "
                f"(RRF={top1.score:.4f}, Vec={top1.vector_score:.3f}, BM25={top1.bm25_score:.2f})"
            )
        else:
            top1_desc = f"`{top1.file_name}#c{top1.chunk_index}` (Cos={top1.score:.4f})"

    return {
        "mode": mode,
        "first_hit_rank": first_hit_rank,
        "hit_at_1": hit_at_1,
        "hit_at_k": hit_at_k,
        "rr": rr,
        "matched_kw": matched_kw,
        "total_kw": len(case.expected_keywords),
        "kw_recall": kw_recall,
        "top1_desc": top1_desc,
    }


def generate_markdown_report(
    per_case_rows: list[tuple[EvalCase, dict[str, Any], dict[str, Any]]],
    top_k: int,
) -> str:
    """生成结构化的 Markdown 对比实验报告。"""
    n = len(per_case_rows)
    vec_metrics = [r[1] for r in per_case_rows]
    hyb_metrics = [r[2] for r in per_case_rows]

    def _agg(metrics_list: list[dict[str, Any]]) -> dict[str, float]:
        return {
            "hit1": sum(1 for m in metrics_list if m["hit_at_1"]) / n * 100,
            "hitk": sum(1 for m in metrics_list if m["hit_at_k"]) / n * 100,
            "mrr": sum(m["rr"] for m in metrics_list) / n,
            "kw_recall": sum(m["kw_recall"] for m in metrics_list) / n * 100,
        }

    vec_agg = _agg(vec_metrics)
    hyb_agg = _agg(hyb_metrics)

    lines: list[str] = [
        f"# 408 专有名词检索对比实验报告（Top-{top_k}，范围：`public`）",
        "",
        "## 1. 逐题命中明细对比",
        "",
        f"| 编号 | 学科 | 测试问题 | 纯向量（首命中排名 / 关键词覆盖 / Top-1） | 向量 + BM25 混合（首命中排名 / 关键词覆盖 / Top-1） |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for case, vm, hm in per_case_rows:
        v_rank = f"Rank {vm['first_hit_rank']} ✅" if vm["first_hit_rank"] else "未命中 ❌"
        h_rank = f"Rank {hm['first_hit_rank']} ✅" if hm["first_hit_rank"] else "未命中 ❌"
        v_cell = f"{v_rank} / {vm['matched_kw']}/{vm['total_kw']} ({vm['kw_recall']*100:.0f}%) / {vm['top1_desc']}"
        h_cell = f"{h_rank} / {hm['matched_kw']}/{hm['total_kw']} ({hm['kw_recall']*100:.0f}%) / {hm['top1_desc']}"
        lines.append(f"| {case.case_id} | {case.subject} | {case.question} | {v_cell} | {h_cell} |")

    lines.extend(
        [
            "",
            "## 2. 整体核心指标汇总",
            "",
            f"| 评测指标 | 纯向量检索 (`vector`) | 向量 + BM25 混合检索 (`hybrid`, RRF) | 差值 (Hybrid - Vector) |",
            "| :--- | :---: | :---: | :---: |",
            f"| **Hit@1（首条命中率）** | {vec_agg['hit1']:.1f}% | {hyb_agg['hit1']:.1f}% | {hyb_agg['hit1'] - vec_agg['hit1']:+.1f}% |",
            f"| **Hit@{top_k}（Top-{top_k} 命中率）** | {vec_agg['hitk']:.1f}% | {hyb_agg['hitk']:.1f}% | {hyb_agg['hitk'] - vec_agg['hitk']:+.1f}% |",
            f"| **MRR@{top_k}（平均倒数排名）** | {vec_agg['mrr']:.4f} | {hyb_agg['mrr']:.4f} | {hyb_agg['mrr'] - vec_agg['mrr']:+.4f} |",
            f"| **平均关键词覆盖率 (Recall@{top_k})** | {vec_agg['kw_recall']:.1f}% | {hyb_agg['kw_recall']:.1f}% | {hyb_agg['kw_recall'] - vec_agg['kw_recall']:+.1f}% |",
            "",
            "## 3. 实验分析要点（复试参考）",
            "",
            "- **纯向量检索（Dense）**：擅长理解语义等价表达（例如用不同口语描述同一概念），但在面对精确缩写、数值公式（如 `TLB`、`PV`、`01/10` 溢出、`MaxSize` 公式）时，可能因语义向量平滑特性被相近主题干扰。",
            "- **向量 + BM25 混合检索（Hybrid + RRF）**：通过 `jieba` 中文分词与专业术语提取，利用 BM25 强化字面精确匹配，再借助 RRF（倒数排名融合）避免量纲差异，兼顾语义泛化与专有名词高召回，通常在 MRR 与关键词覆盖率上表现更稳定。",
        ]
    )

    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对比纯向量检索与向量+BM25混合检索在 408 专有名词上的命中表现"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="每道题召回的切片数量（默认: 3）",
    )
    parser.add_argument(
        "--auto-ingest",
        action="store_true",
        help="若检测到 chroma_db 尚未建立，自动先运行建库脚本",
    )
    parser.add_argument(
        "--save",
        type=str,
        default="",
        help="可选：将生成的 Markdown 报告写入指定文件路径（例如 eval_report.md）",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    engine = RAGEngine()

    if not engine.is_ready():
        if args.auto_ingest:
            print("⏳ 检测到尚未构建知识库，正在自动执行 ingest 建库...")
            build_knowledge_base()
            engine.reload()
        else:
            print("❌ 错误：未检测到有效的 Chroma 向量知识库（chroma_db/ 为空或不存在）。")
            print("👉 请先运行 `python ingest.py` 建库，或使用 `python evaluate.py --auto-ingest` 自动建库并评测。")
            raise SystemExit(1)

    rows: list[tuple[EvalCase, dict[str, Any], dict[str, Any]]] = []
    for case in EVAL_CASES:
        vec_res = evaluate_single_mode(engine, case, mode="vector", top_k=args.top_k, scope="public")
        hyb_res = evaluate_single_mode(engine, case, mode="hybrid", top_k=args.top_k, scope="public")
        rows.append((case, vec_res, hyb_res))

    report_md = generate_markdown_report(rows, top_k=args.top_k)
    print(report_md)

    if args.save:
        out_path = Path(args.save)
        out_path.write_text(report_md, encoding="utf-8")
        print(f"\n💾 对比实验报告已保存至：{out_path.resolve()}")


if __name__ == "__main__":
    main()
