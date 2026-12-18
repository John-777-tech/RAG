# Bridge RAG

Bridge RAG 是一个基于层次化抽象树（AbstractTree）和 Cuckoo Filter 的高效检索增强生成（RAG）系统。该系统通过构建语义化的抽象层次结构，实现了更精准的文档检索和更高质量的答案生成。

> 当前研究源码快照：`Bridge-RAG V10 Guarded Exchange`，底层使用
> `bridge-rag-v4-entity-context` 索引。`search_method=7` 使用独立的版本化索引，
> 不覆盖既有 baseline。论文对齐项、改进开关和验证方式见
> [BRIDGE_RAG_ALIGNMENT.md](BRIDGE_RAG_ALIGNMENT.md)。

当前版本在 V4 的自适应摘要窗口、实体重要性、上下文语义指纹、自适应树遍历、
分层 Prompt 与无实体兜底基础上，继续加入证据覆盖、事实片段排序、父子关系导航、
连贯证据组以及保守的 guarded exchange。最新模块位于
`rag_base/bridge_guarded_exchange.py`，对应实验入口为
`benchmark/run_bridge_guarded_exchange.py`。

## 📋 目录

- [核心特性](#核心特性)
- [系统架构](#系统架构)
- [快速开始](#快速开始)
- [安装指南](#安装指南)
- [使用指南](#使用指南)
- [搜索方法](#搜索方法)
- [数据集支持](#数据集支持)
- [评估指标](#评估指标)
- [项目结构](#项目结构)
- [API 配置](#api-配置)
- [常见问题](#常见问题)

## 🎯 核心特性

### 1. 层次化抽象树（AbstractTree）
- **确定性的多层结构**：连续叶摘要按固定分支因子自底向上递归聚合，LLM只生成内部摘要内容，不再任意指定父子边
- **多层级检索**：支持从根节点到叶子节点的多层级检索，逐步细化检索范围
- **语义化组织**：基于内容语义而非简单顺序组织文档，提高检索准确性

### 2. Cuckoo Filter 快速检索
- **高效实体映射**：使用 Cuckoo Filter 实现实体到抽象地址的快速映射
- **低误判率**：相比传统 Bloom Filter，Cuckoo Filter 具有更低的误判率和更好的性能
- **支持动态扩展**：可根据实体数量动态调整过滤器大小

### 3. 多种检索策略
- **向量数据库检索**：基于语义相似度的标准 RAG 检索
- **树结构检索**：利用层次化结构进行定向检索
- **混合检索**：结合向量检索和树结构检索的优势

### 4. 灵活的数据集支持
- **多数据集适配**：支持 MedQA、DART、AESLC、AA_LCR 等多种数据集
- **自动实体提取**：使用 spaCy NER 自动提取实体
- **智能分块**：基于标题和语义的智能文档分块策略

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                      Bridge RAG System                       │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────┐      ┌──────────────┐                    │
│  │   Documents  │ ───> │   Chunking   │                    │
│  │   (Raw Text) │      │   & Indexing │                    │
│  └──────────────┘      └──────────────┘                    │
│         │                      │                            │
│         │                      ▼                            │
│         │            ┌──────────────────┐                   │
│         │            │  Vector Database │                   │
│         │            │  (Chunks +       │                   │
│         │            │   Abstracts)     │                   │
│         │            └──────────────────┘                   │
│         │                      │                            │
│         │                      ▼                            │
│         │            ┌──────────────────┐                   │
│         └──────────> │  Abstract Tree  │                   │
│                      │  Construction   │                   │
│                      │  (LLM-based)    │                   │
│                      └──────────────────┘                   │
│                               │                             │
│                               ▼                             │
│                      ┌──────────────────┐                   │
│                      │ Abstract Forest  │                   │
│                      │  (Collection of   │                   │
│                      │   AbstractTrees) │                   │
│                      └──────────────────┘                   │
│                               │                             │
│                               ▼                             │
│                      ┌──────────────────┐                   │
│                      │  Cuckoo Filter   │                   │
│                      │  (Entity ->      │                   │
│                      │   Abstract Map)  │                   │
│                      └──────────────────┘                   │
│                               │                             │
│                               ▼                             │
│  ┌──────────────┐      ┌──────────────────┐               │
│  │    Query     │ ───> │   RAG Complete    │               │
│  │              │      │   (Retrieval +    │               │
│  │              │      │    Generation)     │               │
│  └──────────────┘      └──────────────────┘               │
│                               │                             │
│                               ▼                             │
│                      ┌──────────────────┐                   │
│                      │   LLM Response   │                   │
│                      │   (Final Answer) │                   │
│                      └──────────────────┘                   │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### 核心组件说明

1. **Vector Database (RagVecDB)**
   - 存储文档 chunks 和 abstracts 的向量表示
   - 支持快速语义相似度搜索
   - 位置：`lab-1806-vec-db-main/`

2. **AbstractTree**
   - 层次化的抽象节点树结构
   - 每个节点包含摘要、pair_id 和 chunk_ids
   - 使用 LLM 构建语义化的父子关系
   - 位置：`trag_tree/abstract_tree.py`

3. **AbstractForest**
   - 多个 AbstractTree 的集合
   - 每个树对应一个文档或文档组
   - 位置：`trag_tree/build.py`

4. **Cuckoo Filter**
   - 实体到抽象地址的快速映射
   - 支持高效的实体查询
   - 位置：`trag_tree/hash.py`, `trag_tree/set_cuckoo_abstract_addresses.py`

5. **RAG Complete**
   - 核心检索和生成逻辑
   - 整合向量检索、树结构检索和 LLM 生成
   - 位置：`rag_base/rag_complete.py`

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆仓库
git clone <repository-url>
cd CFT-RAG-2025

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt  # 如果有requirements.txt
# 或手动安装主要依赖
pip install openai sentence-transformers spacy datasets huggingface_hub
pip install rouge-score nltk bert-score
```

### 2. 配置 API Key

创建 `.env` 文件：

```bash
# 支持 ARK API 或 OpenAI API
ARK_API_KEY=your_ark_api_key_here
# 或
OPENAI_API_KEY=your_openai_api_key_here

# 可选配置
BASE_URL=https://ark.cn-beijing.volces.com/api/v3
MODEL_NAME=ge2.5-pro
```

### 3. 下载数据集

```bash
# 使用内置脚本下载数据集
python benchmark/load_datasets.py --dataset medqa
python benchmark/load_datasets.py --dataset dart
python benchmark/load_datasets.py --dataset aeslc
```

### 4. 构建索引和 AbstractForest

```bash
# 为 MedQA 数据集构建 AbstractForest
python build_dart_medqa_forest.py --dataset-type medqa

# 为 DART 数据集构建
python build_dart_medqa_forest.py --dataset-type dart

# 为 AA_LCR 数据集构建
python build_dart_medqa_forest.py --dataset-type aa_lcr
```

### 5. 运行基准测试

```bash
# 运行 MedQA 基准测试（使用 Cuckoo Filter，深度=1）
python benchmark/run_benchmark.py \
    --dataset ./datasets/processed/medqa.json \
    --vec-db-key medqa \
    --search-method 7 \
    --max-hierarchy-depth 1 \
    --entities-file-name extracted_data/medqa_entities_list \
    --max-samples 10 \
    --output ./benchmark/results/medqa_test.json
```

## 📦 安装指南

### 系统要求

- Python 3.8+
- API Key（ARK API 或 OpenAI API）

### 依赖安装

主要依赖包：

```bash
# 核心依赖
pip install openai sentence-transformers
pip install spacy datasets huggingface_hub
pip install python-dotenv tiktoken

# 评估依赖
pip install rouge-score nltk bert-score

# 向量数据库（如果需要从源码安装）
cd lab-1806-vec-db-main
pip install -e .
```

### spaCy 模型安装

```bash
# 英文模型
python -m spacy download en_core_web_sm

# 中文模型（如果需要）
python -m spacy download zh_core_web_sm
```

## 📖 使用指南

### 1. 提取实体和 Chunks

```bash
# 从数据集中提取实体和 chunks
python benchmark/extract_entities_and_chunks.py \
    --dataset ./datasets/unified/lcr \
    --dataset-type aa_lcr \
    --output-dir ./extracted_data \
    --chunks-per-node 5 \
    --stop-at 3  # 可选：限制处理的文件数量
```

### 2. 构建 AbstractForest

```bash
# 使用 build_dart_medqa_forest.py
python build_dart_medqa_forest.py --dataset-type medqa

# 或使用 build.py 直接构建
python -c "from trag_tree import build; build.build_abstract_forest_and_entity_mapping(...)"
```

### 3. 运行基准测试

```bash
# 基本用法
python benchmark/run_benchmark.py \
    --dataset ./datasets/processed/medqa.json \
    --vec-db-key medqa \
    --search-method 7 \
    --max-hierarchy-depth 1 \
    --entities-file-name extracted_data/medqa_entities_list \
    --output ./benchmark/results/medqa_results.json

# 限制样本数量（用于快速测试）
python benchmark/run_benchmark.py \
    --dataset ./datasets/processed/medqa.json \
    --vec-db-key medqa \
    --search-method 7 \
    --max-hierarchy-depth 1 \
    --entities-file-name extracted_data/medqa_entities_list \
    --max-samples 100 \
    --output ./benchmark/results/medqa_100.json
```

### 4. 评估结果

```bash
# 使用配置文件评估多个方法
python benchmark/evaluate_all_methods.py \
    --config benchmark/evaluation_config.json \
    --output benchmark/results/evaluation_summary.json

# 或直接指定文件
python benchmark/evaluate_all_methods.py \
    --files \
        ./benchmark/results/medqa_baseline.json \
        ./benchmark/results/medqa_cuckoo_depth1.json \
        ./benchmark/results/medqa_cuckoo_depth2.json \
    --names "Baseline" "Depth=1" "Depth=2" \
    --output benchmark/results/evaluation_summary.json
```

## 🔍 搜索方法

Bridge RAG 支持多种搜索方法，通过 `--search-method` 参数指定：

| 方法 | 值 | 说明 |
|------|-----|------|
| Vector DB Only | 0 | 仅使用向量数据库检索（标准 RAG） |
| Naive Tree-RAG | 1 | 简单的树结构检索（BFS） |
| Bloom Filter Search | 2 | 使用 Bloom Filter 的树结构检索 |
| Improved Bloom Filter | 5 | 改进的 Bloom Filter 检索 |
| **Cuckoo Filter** | **7** | **使用 Cuckoo Filter 的树结构检索（推荐）** |
| ANN Tree-RAG | 8 | 使用近似最近邻的树结构检索 |
| ANN Graph-RAG | 9 | 使用近似最近邻的图结构检索 |

### 推荐配置

- **生产环境**：`search_method=7`（Cuckoo Filter），`max_hierarchy_depth=1`, `2`或`3`
- **快速测试**：`search_method=0`（Baseline: 标准 RAG）

## 📊 数据集支持

### 已支持数据集

1. **MedQA** - 医学问答数据集
   - 来源：https://github.com/jind11/MedQA
   - 格式：JSONL
   - 实体文件：`extracted_data/medqa_entities_list.txt`

2. **DART** - 数据到文本生成数据集
   - 来源：https://huggingface.co/datasets/dart
   - 格式：HuggingFace Dataset
   - 实体文件：`extracted_data/dart_entities_list.txt`

3. **AESLC** - 邮件摘要数据集
   - 来源：https://huggingface.co/datasets/Yale-LILY/aeslc
   - 格式：HuggingFace Dataset
   - 实体文件：`extracted_data/aeslc_entities_list.txt`

4. **AA_LCR** - 长文本数据集
   - 支持子文件夹路径过滤
   - 格式：JSON
   - 实体文件：`extracted_data/aalcr_entities_list.txt`

### 添加新数据集

1. **准备数据**：将数据集转换为 JSON 格式，包含 `question` 和 `expected_answer` 字段

2. **提取实体和 Chunks**：
```bash
python benchmark/extract_entities_and_chunks.py \
    --dataset ./datasets/your_dataset \
    --dataset-type your_dataset_type \
    --output-dir ./extracted_data
```

3. **构建 AbstractForest**：
```bash
python build_dart_medqa_forest.py --dataset-type your_dataset_type
```

4. **运行基准测试**：
```bash
python benchmark/run_benchmark.py \
    --dataset ./datasets/processed/your_dataset.json \
    --vec-db-key your_dataset_key \
    --search-method 7 \
    --entities-file-name extracted_data/your_dataset_entities_list
```

## 📈 评估指标

系统支持多种评估指标：

- **ROUGE-1, ROUGE-2, ROUGE-L**：基于 n-gram 重叠的摘要评估
- **BLEU**：基于 n-gram 精确匹配的评估
- **BERTScore**：基于 BERT 语义相似度的评估
- **检索时间**：从查询到检索完成的时间
- **生成时间**：LLM 生成答案的时间
- **总时间**：完整的端到端时间


## 📁 项目结构

```
CFT-RAG-2025/
├── rag_base/                    # RAG 核心模块
│   ├── rag_complete.py          # 核心 RAG 逻辑
│   ├── build_index.py           # 索引构建
│   └── embed_model.py           # 嵌入模型
├── trag_tree/                   # 抽象树模块
│   ├── abstract_tree.py         # AbstractTree 实现
│   ├── abstract_node.py         # AbstractNode 实现
│   ├── build.py                 # AbstractForest 构建
│   ├── hash.py                  # Cuckoo Filter 实现
│   └── set_cuckoo_abstract_addresses.py  # Cuckoo Filter 地址映射
├── benchmark/                   # 基准测试模块
│   ├── run_benchmark.py         # 运行基准测试
│   ├── extract_entities_and_chunks.py  # 实体和 chunks 提取
│   ├── evaluate_all_methods.py  # 评估脚本
│   └── load_datasets.py         # 数据集加载
├── entity/                      # 实体识别模块
│   └── ruler.py                 # spaCy 实体识别增强
├── build_dart_medqa_forest.py   # 构建 AbstractForest 主脚本
├── main.py                      # 主入口脚本
├── lab-1806-vec-db-main/       # 向量数据库实现
├── datasets/                    # 数据集目录
│   ├── processed/              # 处理后的数据集
│   └── unified/                # 统一格式的数据集
├── extracted_data/             # 提取的实体和 chunks
├── vec_db_cache/               # 向量数据库缓存
├── abstract_forest_cache/      # AbstractForest 缓存
└── benchmark/results/          # 基准测试结果
```

## 🔧 API 配置

### ARK API 配置

```bash
# .env 文件
ARK_API_KEY=your_ark_api_key
BASE_URL=https://ark.cn-beijing.volces.com/api/v3
MODEL_NAME=ge2.5-pro
```

### OpenAI API 配置

```bash
# .env 文件
OPENAI_API_KEY=your_openai_api_key
MODEL_NAME=gpt-4
```

### API 选择逻辑

系统会按以下顺序选择 API：
1. 如果设置了 `ARK_API_KEY`，使用 ARK API
2. 否则，如果设置了 `OPENAI_API_KEY`，使用 OpenAI API
3. 如果都未设置，会报错

## ❓ 常见问题

### 1. 如何选择合适的分层深度？

- **depth=1**：快速检索，适合实时查询
- **depth=2**：平衡检索质量和速度（推荐）
- **depth=3**：最高质量，但检索时间较长

### 2. 为什么 AbstractForest 构建很慢？

AbstractForest 构建需要：
- 生成所有 abstracts（使用 LLM）
- 构建层次化结构（使用 LLM）
- 建立实体映射

建议：
- 使用缓存机制（系统会自动缓存）
- 首次构建后，后续加载会很快
- 可以限制 `tree_num_max` 和 `node_num_max` 参数

### 3. 如何提高检索质量？

1. **增加分层深度**：`max_hierarchy_depth=2` 或 `3`
2. **调整 chunks_per_node**：根据文档特点调整（通常 2-5）
3. **优化实体提取**：确保实体列表完整且准确
4. **使用 Cuckoo Filter**：`search_method=7`

### 4. 缓存文件在哪里？

- **向量数据库缓存**：`vec_db_cache/`
- **AbstractForest 缓存**：`abstract_forest_cache/`
- **实体映射缓存**：`entity_forest_cache/`

### 5. 如何清理缓存？

```bash
# 清理所有缓存（谨慎操作）
rm -rf vec_db_cache/*
rm -rf abstract_forest_cache/*
rm -rf entity_forest_cache/*
```

### 6. 支持中文数据集吗？

是的，系统支持中文数据集。需要：
1. 安装中文 spaCy 模型：`python -m spacy download zh_core_web_sm`
2. 实体文件使用中文实体
3. 系统会自动检测语言（通过实体文件名）

### 7. 如何调试检索过程？

启用调试模式：

```python
answer = rag_complete(
    query=query,
    vec_db=vec_db,
    forest=abstract_forest,
    nlp=nlp,
    search_method=7,
    debug=True  # 启用调试输出
)
```

## 📝 许可证

请查看 `LICENSE` 文件了解许可证信息。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系方式

如有问题或建议，请通过 Issue 联系。

---

**Bridge RAG** - 连接文档与答案的智能桥梁 🌉

