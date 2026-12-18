# Bridge-RAG 论文对齐与自适应改进

## 保持不变的内容

- baseline 实现、baseline 结果和 baseline 启动脚本未纳入本次实验重跑范围。
- `search_method=7` 使用版本化向量索引键，避免覆盖之前的 baseline 缓存。

## 论文 Algorithm 1 对齐

1. 固定窗口兼容模式使用论文中的 `n=5`。
2. Cuckoo 查询经过真实的 fingerprint/bucket lookup，并在命中时更新 temperature。
3. 父节点与子节点分别在最大深度 `d` 内扩展，不再只处理 `d=2` 或无限展开。
4. Abstract-to-Chunk 使用摘要节点显式保存的 `chunk_ids`，不再假设
   `pair_id * n + offset`，因此同时兼容固定窗口和可变窗口。
5. top-k 相似度只在扩展后的候选 Chunk 集合中计算。向量库仅在第一次查询时建立
   ID 缓存，后续查询不再全库扫描两次。
6. AbstractTree 包含真实的叶、中层和高层摘要；内部节点由相邻子摘要递归汇总得到。
7. 检索时间与生成时间使用请求级 ContextVar 记录，避免并发 benchmark 互相覆盖。

## 已实现的改进

- 自适应摘要窗口：同时检查相邻相似度和窗口中心相似度，默认范围为 2-8。
- 实体重要性：使用 TF-IDF、局部频率和首次出现位置为实体-摘要边赋权。
- 摘要实体保留：摘要 Prompt 显式列出优先实体/术语及其属性保留要求。
- 语义二次校验：Cuckoo 命中后，对 `query + entity` 与摘要向量生成
  16/32/64 位 random-hyperplane LSH signature，并按 Hamming 距离过滤。
- 自适应遍历：全局问题向上、事实问题向下、综合问题双向；最大预算仍由 `d` 控制。
- 分层 Prompt：按 Global Background、Logical Relations、Factual Evidence 组织上下文。
- 无实体兜底：从中层摘要检索初始节点，再按树结构展开到原始 Chunk。

## 配置

环境变量均以 `BRIDGE_` 开头。常用配置：

```text
BRIDGE_ADAPTIVE_WINDOW=1
BRIDGE_CHUNKS_PER_ABSTRACT=5
BRIDGE_MIN_WINDOW=2
BRIDGE_MAX_WINDOW=8
BRIDGE_WINDOW_SIMILARITY_THRESHOLD=0.58
BRIDGE_MAX_DEPTH=3
BRIDGE_ADAPTIVE_TRAVERSAL=1
BRIDGE_SEMANTIC_SIGNATURE_BITS=32
BRIDGE_SEMANTIC_HAMMING_THRESHOLD=0.38
BRIDGE_ENTITY_SCORE_THRESHOLD=0.18
```

需要严格复现论文固定窗口时，设置：

```text
BRIDGE_ADAPTIVE_WINDOW=0
BRIDGE_ADAPTIVE_TRAVERSAL=0
BRIDGE_CHUNKS_PER_ABSTRACT=5
BRIDGE_MAX_DEPTH=3
```

## 编译 Cuckoo Filter

```bash
cmake -S TRAG-cuckoofilter -B TRAG-cuckoofilter/build-local
cmake --build TRAG-cuckoofilter/build-local --parallel
```

构建脚本使用当前 Python 环境，不再包含某台机器的硬编码 Python 路径。

## 验证

纯 Python 单元测试不会调用模型 API，也不会运行 baseline：

```bash
python -m unittest discover -s tests -v
```

正式数据首次使用改进版索引时需要重新构建 `search_method=7` 的摘要和向量索引；
这是因为自适应窗口改变了 Abstract-to-Chunk 地址，不能复用旧版 `n=2` 索引。
