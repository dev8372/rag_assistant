# 📚 RAG 个人知识库问答系统（Lightweight Local RAG Assistant）

一个轻量级、可复现、注重隐私隔离的本地 **RAG（检索增强生成）个人知识库问答系统**。  
代码零黑盒封装、模块边界清晰、中文注释详尽，既适合个人日常笔记与 408 考研复习问答，也便于深入理解 RAG 底层原理与复试技术答辩。

---

## ✨ 核心特性

- **多格式文档解析**：递归支持 `.md`、`.txt`、`.pdf` 文档，中文语义边界滑动窗口切分（`chunk_size=400`, `chunk_overlap=80`）。
- **本地中文轻量向量化**：采用 `BAAI/bge-small-zh-v1.5`（约 95MB，CPU 友好）生成 L2 归一化向量，持久化存储于本地 `Chroma` 向量库。
- **双模式可切换检索**：支持 **纯向量检索** 与 **向量 + BM25 混合检索（RRF 倒数排名融合）**，兼顾语义泛化与 408 专有名词（如 `TLB`、`PV`、`01/10` 溢出）精确召回。
- **严格隐私隔离设计**：`docs/public/` 与 `docs/private/` 目录物理分离 + 元数据 `scope` 过滤 + `.gitignore` 严格拦截私密数据与向量库上传。
- **双重防幻觉机制**：检索低分兜底 + 严格 System Prompt（强制忠于原文、自然标注来源、无依据时明确回复“知识库中未提及”）。
- **进阶 Agent 读写能力（Human-in-the-loop）**：基于 OpenAI Function Calling 接入只读查目录/读原文工具与写操作提案工具；对话指挥增改笔记时，先弹出 **Unified Diff 对比与人工确认按钮**，确认后安全落盘并执行 **Chroma 单文档增量更新（Upsert）+ BM25 热刷新**。
- **多模型无缝切换**：基于 OpenAI 兼容协议，仅需修改 `.env` 即可切换 **DeepSeek / 通义千问 Qwen / 本地 Ollama**。
- **可复现对比实验**：内置 `evaluate.py`，一键输出 5 道 408 专有名词的纯向量 vs 混合检索 Markdown 对比表格（Hit@1 / Hit@3 / MRR@3 / 关键词覆盖率）。

---

## 🏗️ 系统架构与数据流图

```mermaid
flowchart TD
    subgraph Offline["离线建库流程 (ingest.py)"]
        D1["docs/public/ (公开 408 笔记)"] --> L["递归解析器 (.md / .txt / .pdf)"]
        D2["docs/private/ (本地隐私文档, 可选)"] --> L
        L --> S["中文语义边界滑动窗口切分 (chunk_size=400, overlap=80)"]
        S --> M["注入元数据 (file_name, rel_path, scope, chunk_index)"]
        M --> E1["BAAI/bge-small-zh-v1.5 向量化 (L2 归一化)"]
        E1 --> DB[("本地 Chroma 持久化向量库 (chroma_db/)")]
    end

    subgraph Online["在线检索、生成与 Agent 闭环 (rag_engine.py + note_agent.py + app.py)"]
        Q["用户消息 + 配置 (Agent/只读 | mode | scope)"] --> R1["向量检索 (BGE Query 指令前缀 + 余弦相似度)"]
        Q --> R2["BM25 稀疏检索 (jieba 中文分词 + 术语提取)"]
        DB --> R1
        DB --> R2
        R1 --> F["检索模式路由 / RRF 倒数排名融合"]
        R2 --> F
        F --> T["Top-3 相关片段 + 分数与元数据"]
        T --> P["防幻觉 Prompt + Function Calling 工具声明"]
        P --> LLM["OpenAI 兼容大模型 (DeepSeek / Qwen / Ollama)"]
        LLM -->|"纯问答"| UI["Streamlit 对话界面 + 可折叠引用来源原文"]
        LLM -->|"只读工具 (list / read)"| RT["自动查询目录或读取原文 (ReAct Loop)"]
        RT --> LLM
        LLM -->|"写操作提案 (propose_note_change)"| HITL["弹出 Diff 预览 + 人工确认 (Human-in-the-loop)"]
        HITL -->|"点击确认写入"| UPS["落盘 + 单文档增量更新索引 (upsert_document_to_kb)"]
        UPS --> DB
    end
```

---

## 📁 项目目录结构

```text
rag_assistant/
├── docs/                                         # 知识库文档根目录
│   ├── public/                                   # 可公开的 408 示例笔记（可提交 Git）
│   │   ├── 01_数据结构_线性表与二叉树核心.md
│   │   ├── 02_计算机组成原理_存储系统与TLB.md
│   │   └── 03_操作系统_进程死锁与PV操作.md
│   └── private/                                  # [已忽略] 仅本地保存的个人信息/计划（严禁上传 Git）
├── chroma_db/                                    # [已忽略] 本地持久化 Chroma 向量数据库（自动生成）
├── .env                                          # [已忽略] 本地真实 API 密钥配置（由 .env.example 复制）
├── .env.example                                  # 环境变量配置模板（含 DeepSeek / Qwen / Ollama 示例）
├── .gitignore                                    # 严格隐私与缓存忽略规则
├── requirements.txt                              # Python 依赖清单
├── ingest.py                                     # 文档解析、文本切分、全量建库与单文档增量更新 (Upsert)
├── rag_engine.py                                 # 核心引擎：纯向量 / 混合检索（RRF）+ 防幻觉生成
├── note_agent.py                                 # 进阶 Agent：Function Calling 笔记增改提案与人工确认落盘
├── app.py                                        # Streamlit Web 交互界面（含 Diff 预览与人工确认卡片）
├── evaluate.py                                   # 408 专有名词检索对比实验脚本
└── README.md                                     # 项目说明文档
```

---

## 🔒 本地隐私隔离设计说明

本项目针对个人知识库中「公开学习笔记」与「个人敏感计划」共存的场景，设计了**多维隐私隔离机制**：

1. **目录物理隔离**：
   - `docs/public/`：存放可公开的 408 课程笔记或技术资料，可正常提交至 GitHub。
   - `docs/private/`：存放仅本地保存的个人信息、考研时间表、健身计划等敏感文档；即便仓库被他人克隆时不存在该目录，`ingest.py` 也会优雅跳过而不报错。
2. **Git 严格防泄露（`.gitignore`）**：
   - 已在 `.gitignore` 中明确忽略 `docs/private/`、`chroma_db/`（因为向量库内含私密文本切片原文！）以及 `.env`（含 API Key）。
   - 推送代码到 GitHub 前，建议始终执行 `git status --ignored` 核对，确认私密目录与向量库未被跟踪。
3. **运行态元数据过滤（`scope`）**：
   - 建库时自动为每条切片打上 `scope="public"` 或 `scope="private"` 元数据标签。
   - 在 Streamlit 侧边栏演示或共享屏幕时，可将检索范围一键切换为 **「仅公开笔记 (public)」**，彻底杜绝私密内容在问答中被召回展示。
4. **全链路离线部署（可选，极致隐私）**：
   - 本项目的 Embedding（`BAAI/bge-small-zh-v1.5`）与向量库（`Chroma`）默认均运行在本地；若 LLM 后端同时切换为 **本地 Ollama**，即可实现「文档解析 → 向量检索 → 模型生成」全流程离线，**私密文档数据 100% 不离开本机**。

---

## 🚀 快速启动指南

### 1. 环境准备

> 推荐使用 **Python 3.10 ~ 3.12**（`chromadb` 与 `torch` 预编译轮子最稳定；若使用 Python 3.13 请先升级 `pip` 至最新版本）。

```bash
# 1. 创建并激活虚拟环境（Windows PowerShell）
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# （Linux / macOS 激活方式：source .venv/bin/activate）

# 2. 升级 pip 并安装依赖
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. 配置环境变量 `.env`

复制 `.env.example` 为 `.env`，并按实际使用的大模型后端填入配置：

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```

支持三种常见后端（三选一填入 `.env`）：

- **DeepSeek API（推荐，性价比高、中文与 408 理解强）**：
  ```env
  LLM_API_KEY=sk-xxxxxxxx
  LLM_BASE_URL=https://api.deepseek.com/v1
  LLM_MODEL=deepseek-chat
  ```
- **通义千问 Qwen（阿里云百炼，国内直连稳定）**：
  ```env
  LLM_API_KEY=sk-xxxxxxxx
  LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
  LLM_MODEL=qwen-plus
  ```
- **本地离线方案：Ollama（零 API 费用 + 数据 100% 不出本机）**：
  > 适合频繁检索 `docs/private/` 个人隐私文档、希望完全断网离线运行的场景。

  1. 安装 [Ollama](https://ollama.com/) 并拉取中文表现优秀的本地模型：
     ```bash
     # 推荐（8GB+ 显存或 16GB+ 内存，中文理解与防幻觉指令遵循更稳）
     ollama pull qwen2.5:7b

     # 轻量备选（显存/内存紧张时使用）
     ollama pull qwen2.5:3b
     ```
  2. 确认 Ollama 本地服务正在运行（默认监听 `http://localhost:11434`），在 `.env` 中配置：
     ```env
     LLM_API_KEY=ollama
     LLM_BASE_URL=http://localhost:11434/v1
     LLM_MODEL=qwen2.5:7b
     ```

> 💡 **国内网络下载 Embedding 模型提示**：首次运行会自动从 HuggingFace 下载 `BAAI/bge-small-zh-v1.5`（约 95MB）。若下载较慢，可在 `.env` 中取消注释 `HF_ENDPOINT=https://hf-mirror.com` 启用国内镜像加速。

### 3. 构建本地向量知识库

```bash
python ingest.py
```

成功运行后会输出解析文档数（区分 `public` / `private`）、生成切片数及建库耗时，并在本地生成 `chroma_db/`。

### 4. 启动 Streamlit Web 界面

```bash
streamlit run app.py
```

启动后浏览器会自动打开 `http://localhost:8501`，即可在左侧边栏自由切换检索模式、隐私范围、上传新文档并一键重建知识库，在右侧进行多轮问答并展开查看引用来源原文。

---

## 🧪 运行 408 检索对比实验

运行以下命令，针对 5 道 408 专有名词高频题（死锁必要条件、TLB 快表访存次数、PV 操作初值、循环队列公式、变形补码溢出判断），自动对比 **纯向量检索** 与 **向量 + BM25 混合检索** 的命中情况：

```bash
# 确保已执行 python ingest.py 后运行
python evaluate.py

# 或自动检查建库并输出 Markdown 报告文件
python evaluate.py --auto-ingest --save eval_report.md
```

终端将直接输出包含 **Hit@1、Hit@3、MRR@3、关键词覆盖率** 的完整 Markdown 对比表格，可直接复制到实验记录或复试 PPT 中展示。

---

## 💡 核心原理速览（面试复习参考）

| 模块 | 关键设计 | 为什么这样做？ |
| :--- | :--- | :--- |
| **文本切分** | `chunk_size=400`, `overlap=80`，优先在段落/中文句末标点切分 | 避免公式和句子被硬截断导致语义残缺；重叠窗口缓解跨块信息割裂 |
| **向量检索** | `BAAI/bge-small-zh-v1.5` + Query 指令前缀 + L2 归一化 + 余弦距离 | 轻量高效、中文表现优秀；归一化后内积等价余弦相似度，便于设置阈值 |
| **混合检索** | Dense 向量 + `jieba` 分词 BM25 + **RRF 倒数排名融合** | 解决纯向量对专有名词/缩写/符号敏感度不足的问题；RRF 避免两路得分量纲不一致 |
| **防幻觉控制** | 检索低分兜底 + 严格 System Prompt + `temperature=0.1` | 强制忠于参考片段、附带来源溯源，知识库未覆盖时直接拒答“知识库中未提及” |
| **Agent 读写闭环** | Function Calling + **Human-in-the-loop Diff 确认** + **单文档增量 Upsert** | 避免大模型幻觉直接破坏本地笔记；确认后仅重算修改文档的切片，亚秒级热生效 |
