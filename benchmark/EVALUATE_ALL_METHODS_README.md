# 批量评估多个方法的使用说明

## 功能

`evaluate_all_methods.py` 可以批量评估多个方法的结果文件，并生成汇总表格，包含以下指标：

- **ROUGE-1, ROUGE-2, ROUGE-L**: 基于n-gram重叠的摘要评估指标
- **BLEU**: 基于n-gram精确匹配的评估指标
- **BERTScore**: 基于BERT语义相似度的评估指标
- **平均检索时间(秒)**: 从结果文件中读取的平均检索时间
- **平均生成时间(秒)**: 从结果文件中读取的平均生成时间
- **平均总时间(秒)**: 从结果文件中读取的平均总时间

## 使用方法

### 方法1：使用配置文件（推荐）

1. 复制示例配置文件：
```bash
cp benchmark/evaluation_config.json.example benchmark/evaluation_config.json
```

2. 编辑 `benchmark/evaluation_config.json`，填写要评估的文件和方法名称：
```json
{
  "methods": [
    {
      "file": "./benchmark/results/medqa_baseline.json",
      "name": "Baseline"
    },
    {
      "file": "./benchmark/results/medqa_cuckoo_depth1.json",
      "name": "Depth=1"
    },
    {
      "file": "./benchmark/results/medqa_cuckoo_depth2.json",
      "name": "Depth=2"
    },
    {
      "file": "./benchmark/results/medqa_cuckoo_depth3.json",
      "name": "Depth=3"
    }
  ]
}
```

3. 运行评估：
```bash
python benchmark/evaluate_all_methods.py \
    --config benchmark/evaluation_config.json \
    --output benchmark/results/evaluation_summary.json
```

### 方法2：使用命令行参数

```bash
python benchmark/evaluate_all_methods.py \
    --files \
        ./benchmark/results/medqa_baseline.json \
        ./benchmark/results/medqa_cuckoo_depth1.json \
        ./benchmark/results/medqa_cuckoo_depth2.json \
        ./benchmark/results/medqa_cuckoo_depth3.json \
    --names \
        "Baseline" \
        "Depth=1" \
        "Depth=2" \
        "Depth=3" \
    --output benchmark/results/evaluation_summary.json
```

### 方法3：编辑脚本中的配置

直接编辑 `benchmark/evaluate_all_methods.py` 中的 `METHODS_CONFIG` 列表：

```python
METHODS_CONFIG = [
    ["./benchmark/results/medqa_baseline.json", "Baseline"],
    ["./benchmark/results/medqa_cuckoo_depth1.json", "Depth=1"],
    ["./benchmark/results/medqa_cuckoo_depth2.json", "Depth=2"],
    ["./benchmark/results/medqa_cuckoo_depth3.json", "Depth=3"],
]
```

然后运行：
```bash
python benchmark/evaluate_all_methods.py --output benchmark/results/evaluation_summary.json
```

## 输出

脚本会生成：

1. **控制台输出**：表格格式的汇总结果
2. **CSV文件**：`evaluation_summary.csv` - 可以用Excel打开
3. **JSON文件**：`evaluation_summary.json` - 包含完整的评估数据
4. **Markdown文件**（如果pandas可用）：`evaluation_summary.md` - Markdown格式的表格

## 输出表格示例

```
方法        | samples | 平均检索时间(秒) | 平均生成时间(秒) | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU    | BERTScore
------------|---------|-----------------|-----------------|---------|---------|---------|---------|----------
Baseline    | 100     | 0.0130          | 2.82            | 0.5265  | 0.3615  | 0.4448  | 0.7068  | 0.5004
Depth=1     | 100     | 19.39           | 38.51           | 0.2239  | 0.9071  | 0.3457  | 0.9299  | 0.7265
Depth=2     | 100     | 28.81           | 61.51           | 0.5166  | 0.5869  | 0.3575  | 0.9337  | 0.3578
Depth=3     | 100     | 35.21           | 70.24           | 0.5328  | 0.5751  | 0.3578  | 0.9328  | 0.3578
```

## 参数说明

- `--config`: 配置文件路径（JSON格式）
- `--files`: 要评估的结果文件列表（覆盖配置文件）
- `--names`: 对应的方法名称列表（必须与--files数量相同）
- `--output`: 输出汇总结果文件路径（JSON格式，默认：`./benchmark/results/evaluation_summary.json`）
- `--skip-bertscore`: 跳过BERTScore评估（BERTScore首次运行需要下载模型，较慢）

## 注意事项

1. **BERTScore评估较慢**：首次运行需要下载BERT模型（约1.3GB），可能需要10-20分钟。可以使用 `--skip-bertscore` 跳过。

2. **结果文件格式**：结果文件必须是JSON格式，包含以下字段：
   - `answer`: 生成的回答
   - `expected_answer`: 期望答案
   - `retrieval_time`: 检索时间（可选）
   - `generation_time`: 生成时间（可选）
   - `time`: 总时间（可选）

3. **依赖库**：
   - `rouge-score`: ROUGE指标
   - `nltk`: BLEU指标
   - `bert-score`: BERTScore指标（可选）
   - `pandas`: 表格格式化（可选，如果没有会使用简单格式）

