#!/usr/bin/env python
"""使用论文数据集运行benchmark测试
支持MedQA, AESLC, DART数据集
"""

import sys
import json
import os
import time
from pathlib import Path
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
from rag_base.build_index import load_vec_db
from rag_base.rag_complete import rag_complete
from rag_base.bridge_enhancements import BRIDGE_INDEX_VERSION
from trag_tree import build, hash

load_dotenv()


class BenchmarkRunner:
    """Benchmark测试运行器"""
    
    def __init__(self, vec_db_key: str, tree_num_max: int = 50, 
                 entities_file_name: str = "entities_file",
                 search_method: int = 2, node_num_max: int = 2000000,
                 max_hierarchy_depth: int = 3, chunks_per_node: int = 5,
                 data_source_override: str = None):
        self.vec_db_key = vec_db_key
        self.tree_num_max = tree_num_max
        self.entities_file_name = entities_file_name
        self.search_method = search_method
        self.node_num_max = node_num_max
        self.max_hierarchy_depth = max_hierarchy_depth
        self.chunks_per_node = chunks_per_node

        print(f"chunks_per_node: {chunks_per_node}")
        
        # 根据search_method显示不同的加载信息
        if search_method == 7:
            print("正在加载向量数据库和Cuckoo Filter（新架构，不使用实体树）...")
        else:
            print("正在加载向量数据库和实体树...")
        start_time = time.time()
        
        # 加载向量数据库
        # 根据vec_db_key确定数据源路径
        # 使用新的chunks文件构建向量数据库
        if data_source_override:
            data_source = data_source_override
        elif vec_db_key == "medqa":
            data_source = "./extracted_data/medqa_chunks.txt"
        elif vec_db_key == "dart":
            data_source = "./extracted_data/dart_chunks.txt"
        elif vec_db_key == "aeslc":
            # AESLC数据集路径（使用answer字段作为chunks）
            data_source = "./datasets/processed/aeslc.json"
        elif vec_db_key == "triviaqa":
            # TriviaQA数据集路径（使用新的chunks文件）
            data_source = "./extracted_data/triviaqa_chunks.txt"
        elif vec_db_key == "aalcr":
            # aa_lcr数据集路径（使用chunks文件）
            data_source = "./extracted_data/lcr_chunks.txt"
        else:
            # 默认尝试从vec_db_cache加载已存在的数据库
            data_source = "vec_db_cache/"
        
        # Keep previously computed baseline caches untouched.  The improved
        # Bridge-RAG index has a versioned key because its adaptive groups and
        # explicit chunk addresses are not compatible with the old n=2 cache.
        index_key = (
            f"{vec_db_key}_{BRIDGE_INDEX_VERSION}"
            if search_method == 7
            else vec_db_key
        )
        self.vec_db = load_vec_db(
            index_key,
            data_source,
            chunks_per_node=self.chunks_per_node,
            entities_file_name=entities_file_name if search_method == 7 else None,
        )
        print(f"✓ Vector DB加载完成 ({time.time() - start_time:.2f}秒)")
        
        # search_method=0 (baseline RAG) 不需要forest和nlp
        if search_method == 0:
            self.forest = None
            self.nlp = None
            print(f"✓ Baseline RAG模式，跳过Forest和NLP构建 ({time.time() - start_time:.2f}秒)")
        elif search_method == 7:
            # Cuckoo Filter (search_method == 7) - 不需要构建实体树，只需要加载实体列表和初始化spacy
            self.forest = None  # 不使用实体树
            
            # 从实体文件中读取所有实体
            import csv
            entities_list = []
            entities_file_path_csv = f"{entities_file_name}.csv"
            entities_file_path_txt = f"{entities_file_name}.txt"
            
            # 首先尝试从txt文件读取（实体列表，每行一个实体）
            try:
                if os.path.exists(entities_file_path_txt):
                    with open(entities_file_path_txt, "r", encoding='utf-8') as f:
                        for line in f:
                            entity = line.strip()
                            if entity:
                                entities_list.append(entity)
                    print(f"从实体列表文件读取到 {len(entities_list)} 个实体: {entities_file_path_txt}")
                else:
                    # 回退到csv文件（实体关系）
                    if os.path.exists(entities_file_path_csv):
                        with open(entities_file_path_csv, "r", encoding='utf-8') as csvfile:
                            csvreader = csv.reader(csvfile, delimiter=',')
                            for row in csvreader:
                                if len(row) >= 2:
                                    entities_list.append(row[0].strip())
                                    entities_list.append(row[1].strip())
                        print(f"从实体关系文件读取到 {len(entities_list)} 个实体: {entities_file_path_csv}")
                    else:
                        raise FileNotFoundError(f"Neither {entities_file_path_txt} nor {entities_file_path_csv} found")
            except Exception as e:
                print(f"✗ 错误：无法读取实体文件: {e}")
                raise
            
            # 根据实体文件名判断语言：medqa/dart/triviaqa/aalcr是英文，其他默认中文
            language = "en" if any(x in entities_file_name.lower() for x in ["medqa", "dart", "triviaqa", "aeslc", "aalcr"]) else "zh"
            from entity.ruler import enhance_spacy
            self.nlp = enhance_spacy(entities_list, language=language)
            print(f"✓ Spacy模型加载并增强完成（已添加 {len(entities_list)} 个实体模式）")
            
            # Each dataset owns a distinct address space.  Always reset the
            # process-global filter so a sequential AALCR -> MedQA paper run
            # cannot retain stale fingerprints or inherit the wrong capacity.
            hash.change_filter(max(len(entities_list) * 2, 2))
            print(f"✓ Cuckoo Filter已重置，容量: {max(len(entities_list) * 2, 2)}")
            
            # 构建AbstractTree和Entity映射
            # 首先尝试从缓存文件加载
            import pickle
            abstract_cache_dir = "./abstract_forest_cache"
            os.makedirs(abstract_cache_dir, exist_ok=True)
            cache_file_path = (
                f"{abstract_cache_dir}/abstract_forest_{self.vec_db_key}_"
                f"{BRIDGE_INDEX_VERSION}{'_' + os.environ['BRIDGE_FOREST_POLICY'] if os.getenv('BRIDGE_FOREST_POLICY') else ''}.pkl"
            )
            
            if os.path.exists(cache_file_path):
                print(f"正在从缓存加载AbstractTree: {cache_file_path}")
                try:
                    with open(cache_file_path, 'rb') as f:
                        cached_data = pickle.load(f)
                    
                    # 检查缓存是否完整（不是中间步骤的临时缓存）
                    cached_entities_count = cached_data.get('entities_count', 0)
                    is_abstract_forest_only = cached_data.get('abstract_forest_only', False)
                    cached_version = cached_data.get('bridge_index_version')
                    
                    # 如果缓存是中间步骤的（只有AbstractForest，没有实体映射），或者实体数量不匹配，则重新构建
                    if is_abstract_forest_only or cached_entities_count == 0:
                        print(f"⚠ 缓存不完整（abstract_forest_only={is_abstract_forest_only}, entities_count={cached_entities_count}），重新构建")
                        raise ValueError("Incomplete cache")

                    if cached_version != BRIDGE_INDEX_VERSION:
                        print(f"⚠ 缓存版本不匹配 ({cached_version})，重新构建")
                        raise ValueError("Bridge index version mismatch")
                    if os.getenv("BRIDGE_CONTEXTUAL_FINGERPRINTS", "1") != "0":
                        if cached_data.get("context_policy") != "entity-local-window-v1" or cached_data.get("context_index") != os.environ.get("BRIDGE_CONTEXT_INDEX_PATH"):
                            raise ValueError("Persistent entity-context cache mismatch")
                    
                    if len(entities_list) != cached_entities_count:
                        print(f"⚠ 缓存中的实体数量 ({cached_entities_count}) 与当前实体数量 ({len(entities_list)}) 不匹配，重新构建")
                        raise ValueError("Cache mismatch")
                    
                    # 缓存有效，加载数据
                    self.abstract_forest = cached_data['abstract_forest']
                    self.entity_to_abstract_map = cached_data.get('entity_to_abstract_map', {})
                    self.entity_abstract_address_map = cached_data.get('entity_abstract_address_map', {})
                    
                    print(f"✓ 从缓存加载成功，包含 {len(self.abstract_forest)} 个AbstractTree")
                    print(f"  实体映射: {len(self.entity_to_abstract_map)} 个实体，{len([e for e, ids in self.entity_abstract_address_map.items() if ids])} 个有映射的实体")
                    
                    # 更新Cuckoo Filter映射（从缓存中恢复的映射）
                    from trag_tree.set_cuckoo_abstract_addresses import update_cuckoo_filter_with_abstract_addresses
                    print("正在从缓存重建Cuckoo Filter...")
                    update_cuckoo_filter_with_abstract_addresses(
                        self.entity_abstract_address_map
                    )
                except Exception as e:
                    print(f"⚠ 加载缓存失败: {e}，重新构建AbstractTree")
                    # 继续执行构建流程
            
            # 如果缓存不存在或加载失败，重新构建
            if not hasattr(self, 'abstract_forest') or self.abstract_forest is None:
                print("正在构建AbstractTree和Entity映射（新架构）...")
                try:
                    # 获取table_name
                    from rag_base import build_index
                    db_id = id(self.vec_db)
                    table_name = None
                    if hasattr(build_index.load_vec_db, '_db_table_map'):
                        table_name = build_index.load_vec_db._db_table_map.get(db_id)
                    if table_name is None:
                        keys = self.vec_db.get_all_keys()
                        table_name = keys[0] if keys else "default_table"
                    
                    # 构建AbstractForest（多个AbstractTree）和映射
                    # 传递 cache_file_path，让 build.py 内部处理缓存保存（确保保存完整数据）
                    self.abstract_forest, self.entity_to_abstract_map, self.entity_abstract_address_map = build.build_abstract_forest_and_entity_mapping(
                        self.vec_db,
                        entities_list,
                        table_name=table_name,
                        cache_file_path=cache_file_path,
                        chunks_per_node=self.chunks_per_node,
                        entity_nlp=self.nlp,
                    )
                    
                    # 注意：build.py 内部已经保存了完整缓存（包含 entity 映射），这里不需要再次保存
                    # 但如果 build.py 保存失败，这里作为备用保存
                    if not os.path.exists(cache_file_path):
                        print(f"⚠ build.py 未保存缓存，尝试备用保存: {cache_file_path}")
                        try:
                            with open(cache_file_path, 'wb') as f:
                                pickle.dump({
                                    'abstract_forest': self.abstract_forest,
                                    'entity_to_abstract_map': self.entity_to_abstract_map,
                                    'entity_abstract_address_map': self.entity_abstract_address_map,
                                    'abstract_forest_only': False,
                                    'entities_count': len(entities_list),
                                    'bridge_index_version': BRIDGE_INDEX_VERSION,
                                    'chunks_per_node': self.chunks_per_node,
                                }, f)
                            print(f"✓ AbstractTree已保存到缓存（备用保存）")
                        except Exception as e:
                            print(f"⚠ 备用保存缓存失败: {e}，但不影响运行")
                except Exception as e:
                    print(f"✗ 错误：构建AbstractForest失败: {e}")
                    import traceback
                    traceback.print_exc()
                    raise
            
            # 将数据存储到模块级变量，供rag_complete使用
            from rag_base import rag_complete as rag_module
            rag_module._abstract_forest = self.abstract_forest  # 现在是列表
            rag_module._entity_to_abstract_map = self.entity_to_abstract_map
            rag_module._entity_abstract_address_map = self.entity_abstract_address_map  # Cuckoo Filter地址映射
            
            # 统计所有AbstractTree中的abstracts总数
            total_abstracts = sum(len(tree.get_all_nodes()) for tree in self.abstract_forest)
            print(f"✓ AbstractForest已就绪，包含 {len(self.abstract_forest)} 个AbstractTree，共 {total_abstracts} 个abstracts")
            print(f"✓ Cuckoo Filter地址映射已更新：EntityNode地址已替换为AbstractNode地址")

            # Build the ID->vector cache during offline initialization so the
            # first measured query does not pay a full DB scan.
            from rag_base.bridge_retrieval import get_bridge_record_cache, warm_bridge_forest
            table_keys = self.vec_db.get_all_keys()
            bridge_table_name = table_keys[0] if table_keys else "default_table"
            records = get_bridge_record_cache(self.vec_db, bridge_table_name)
            from rag_base.embed_model import get_embed_model
            warm_bridge_forest(self.abstract_forest, records, get_embed_model())
            print("✓ Bridge候选向量缓存已预热")
        else:
            # 其他search_method：构建forest和nlp
            self.forest, self.nlp = build.build_forest(
                tree_num_max, entities_file_name, search_method, node_num_max
            )
            print(f"✓ Forest和NLP加载完成 ({time.time() - start_time:.2f}秒)")
            
            # 根据search_method执行不同的初始化
            if search_method in [4, 8]:
                for entity_tree in self.forest:
                    entity_tree.bfs_hash()
            
            if search_method in [9]:
                from grag_graph.graph import build_graph
                build_graph(entities_file_name)
            
            if search_method in [8, 9]:
                from ann.ann_calc import build_ann
                build_ann()
        
        print(f"✓ 初始化完成 ({time.time() - start_time:.2f}秒)\n")
    
    def evaluate(self, question: str, expected_answer: str = None, subfolder_path: str = None) -> Dict[str, Any]:
        """评估单个问题
        
        Args:
            question: 问题文本
            expected_answer: 期望答案（可选）
            subfolder_path: 子文件夹路径（用于aa_lcr数据集，只查询该路径下的树）
        """
        start_time = time.time()
        
        # 导入rag_complete模块以获取retrieval_time和generation_time
        from rag_base.rag_complete import get_retrieval_time, get_generation_time
        
        # search_method=7 使用 abstract_forest，其他使用 forest
        forest_to_use = self.abstract_forest if self.search_method == 7 else self.forest
        
        # 获取回答
        stream = rag_complete(
            question,
            self.vec_db,
            forest_to_use,  # 根据search_method选择正确的forest
            self.nlp,
            search_method=self.search_method,
            debug=False,
            max_hierarchy_depth=getattr(self, 'max_hierarchy_depth', 3),
            chunks_per_node=getattr(self, 'chunks_per_node', 5),
            subfolder_path=subfolder_path,  # 传递子文件夹路径
        )
        
        answer = ""
        for chunk in stream:
            answer += chunk
        
        elapsed_time = time.time() - start_time
        
        # 获取检索时间和生成时间
        retrieval_time = get_retrieval_time()
        generation_time = get_generation_time()
        
        result = {
            "question": question,
            "answer": answer,
            "expected_answer": expected_answer,
            "time": elapsed_time,
            "answer_length": len(answer)
        }
        
        # 如果检索时间和生成时间可用，添加到结果中
        if retrieval_time is not None:
            result["retrieval_time"] = retrieval_time
        if generation_time is not None:
            result["generation_time"] = generation_time
        if self.search_method == 7:
            from rag_base.bridge_retrieval import get_query_diagnostics
            result["bridge_diagnostics"] = get_query_diagnostics()
            result["generation_max_tokens"] = int(os.getenv("BRIDGE_ANSWER_MAX_TOKENS", "8192"))
        if not answer.strip():
            raise RuntimeError("Model produced an empty answer")
        
        return result
    
    def run_dataset(self, dataset: List[Dict[str, str]], max_samples: int = None, 
                   checkpoint_path: str = None, resume: bool = True, 
                   max_workers: int = 30) -> List[Dict[str, Any]]:
        """在数据集上运行benchmark，支持断点续传和并行处理
        
        Args:
            dataset: 数据集
            max_samples: 最大样本数
            checkpoint_path: checkpoint文件路径（用于保存和恢复进度）
            resume: 是否从checkpoint恢复
            max_workers: 并行处理的线程数（默认10）
        """
        if max_samples:
            dataset = dataset[:max_samples]
        
        # 尝试从checkpoint恢复
        completed_questions = set()
        results = []
        
        if resume and checkpoint_path and os.path.exists(checkpoint_path):
            try:
                print(f"正在从checkpoint恢复: {checkpoint_path}")
                with open(checkpoint_path, 'r', encoding='utf-8') as f:
                    checkpoint_data = json.load(f)
                    if isinstance(checkpoint_data, list):
                        # Failed items must be retried on resume.  Parallel runs
                        # finish out of order, so resume by question identity
                        # instead of slicing the first ``len(results)`` inputs.
                        results = [
                            r for r in checkpoint_data
                            if r.get("question") and not r.get("error")
                            and not str(r.get("answer", "")).startswith("[ERROR:")
                        ]
                        completed_questions = {r['question'] for r in results}
                        print(f"✓ 从checkpoint恢复了 {len(results)} 个已完成的结果")
            except Exception as e:
                print(f"⚠ 读取checkpoint失败: {e}，从头开始运行")
                results = []
                completed_questions = set()
        
        total_start = time.time()
        
        print(f"\n开始测试 {len(dataset)} 个问题...")
        if completed_questions:
            print(f"已完成 {len(completed_questions)} 个，剩余 {len(dataset) - len(completed_questions)} 个")
        print(f"使用并行处理（{max_workers} 个线程）")
        print("=" * 80)
        
        # 准备待处理的任务列表
        pending_items = []
        for i, item in enumerate(dataset, 1):
            question = item.get("prompt", item.get("question", ""))
            expected = item.get("answer", item.get("expected_answer", ""))
            
            if not question:
                continue
            
            question_key = question
            if question_key in completed_questions:
                continue  # 跳过已完成的
            
            pending_items.append((i, item, question, expected, question_key))
        
        if not pending_items:
            print("所有问题已完成，无需处理")
            total_time = time.time() - total_start
            print(f"\n总耗时: {total_time:.2f}秒")
            return results
        
        # 线程安全的锁和共享数据结构
        results_lock = Lock()
        completed_lock = Lock()
        processed_count = [0]  # 使用列表以便在闭包中修改
        
        checkpoint_interval = 10  # 每10个样本保存一次checkpoint
        
        def process_item(args):
            """处理单个问题的函数（用于并行执行）"""
            i, item, question, expected, question_key = args
            
            try:
                # 对于aa_lcr数据集，从item中提取subfolder_path
                subfolder_path = None
                # 支持 "aalcr" 和 "lcr" 两种 vec_db_key
                if self.vec_db_key in ["aalcr", "lcr"]:
                    document_category = item.get("document_category", "")
                    document_set_id = item.get("document_set_id", "")
                    if document_category and document_set_id:
                        # 拼成相对路径，例如: Academia/ac_markets
                        # 使用相对路径格式，与build_index.py中保存的格式一致（相对路径）
                        subfolder_path = os.path.join(document_category, document_set_id)
                        # 规范化路径（统一使用系统路径分隔符，Windows上会是反斜杠）
                        subfolder_path = os.path.normpath(subfolder_path)
                        print(f"[问题 {i}] 查询路径: {subfolder_path}")
                    else:
                        print(f"[问题 {i}] 警告: 无法提取subfolder_path (document_category={document_category}, document_set_id={document_set_id})")
                else:
                    # 非aa_lcr数据集，输出提示信息
                    if i <= 3:  # 只在前几个问题输出，避免输出过多
                        print(f"[问题 {i}] 非aa_lcr数据集 (vec_db_key={self.vec_db_key})，不使用subfolder_path过滤")
                
                result = self.evaluate(question, expected, subfolder_path=subfolder_path)
                result["sample_index"] = i - 1
                
                # 线程安全地更新结果
                with results_lock:
                    results.append(result)
                    processed_count[0] += 1
                    current_count = processed_count[0]
                
                with completed_lock:
                    completed_questions.add(question_key)
                
                print(f"[{i}/{len(dataset)}] ✓ {question[:50]}... (回答长度: {len(result['answer'])} 字符, 耗时: {result['time']:.2f}秒)")
                
                # 定期保存checkpoint（线程安全）
                if checkpoint_path and current_count % checkpoint_interval == 0:
                    try:
                        with results_lock:
                            current_results = results.copy()  # 复制以避免在保存时被修改
                        os.makedirs(os.path.dirname(checkpoint_path) or '.', exist_ok=True)
                        with open(checkpoint_path, 'w', encoding='utf-8') as f:
                            json.dump(current_results, f, ensure_ascii=False, indent=2)
                        print(f"  💾 Checkpoint已保存 ({current_count}/{len(pending_items)})")
                    except Exception as e:
                        print(f"  ⚠ Checkpoint保存失败: {e}")
                
                return result
            except Exception as e:
                error_result = {
                    "question": question,
                    "answer": f"[ERROR: {str(e)}]",
                    "expected_answer": expected,
                    "time": 0,
                    "answer_length": 0,
                    "error": str(e),
                    "sample_index": i - 1,
                }
                with results_lock:
                    results.append(error_result)
                    processed_count[0] += 1
                with completed_lock:
                    completed_questions.add(question_key)
                print(f"[{i}/{len(dataset)}] ✗ 处理失败: {question[:50]}... ({str(e)[:50]})")
                return error_result
        
        # 使用线程池并行处理
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_item = {executor.submit(process_item, item): item for item in pending_items}
            
            # 等待所有任务完成
            for future in as_completed(future_to_item):
                try:
                    future.result()  # 获取结果（如果有异常会在这里抛出）
                except Exception as e:
                    i, item, question, expected, question_key = future_to_item[future]
                    print(f"  ✗ 任务异常: {question[:50]}... ({str(e)[:50]})")
        
        total_time = time.time() - total_start

        # Stable ordering makes checkpoints, evaluation and repeated runs
        # deterministic even though requests complete in parallel.
        question_order = {
            item.get("prompt", item.get("question", "")): index
            for index, item in enumerate(dataset)
        }
        results.sort(key=lambda row: question_order.get(row.get("question", ""), len(dataset)))
        
        # 最终保存checkpoint
        if checkpoint_path:
            try:
                os.makedirs(os.path.dirname(checkpoint_path) or '.', exist_ok=True)
                with open(checkpoint_path, 'w', encoding='utf-8') as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                print(f"\n💾 最终checkpoint已保存: {checkpoint_path}")
            except Exception as e:
                print(f"⚠ 最终checkpoint保存失败: {e}")
        
        print("\n" + "=" * 80)
        print("测试结果汇总")
        print("=" * 80)
        print(f"总问题数: {len(results)}")
        print(f"总耗时: {total_time:.2f}秒")
        if results:
            avg_time = sum(r['time'] for r in results) / len(results)
            avg_length = sum(r['answer_length'] for r in results) / len(results)
            print(f"平均响应时间: {avg_time:.2f}秒")
            print(f"平均回答长度: {avg_length:.0f} 字符")
        print("=" * 80)
        
        return results
    
    def save_results(self, results: List[Dict[str, Any]], output_path: str):
        """保存测试结果"""
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n✓ 结果已保存到: {output_path}")


def load_json_dataset(file_path: str) -> List[Dict[str, str]]:
    """从JSON文件加载数据集"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 如果是字典格式（包含多个数据集），提取第一个
    if isinstance(data, dict):
        # 尝试找到列表格式的数据
        for key, value in data.items():
            if isinstance(value, list):
                return value
        return []
    
    # 如果是列表，直接返回
    if isinstance(data, list):
        return data
    
    return []


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="运行benchmark测试")
    parser.add_argument('--dataset', type=str, required=True,
                       help='数据集JSON文件路径')
    parser.add_argument('--vec-db-key', type=str, default="test",
                       help='向量数据库key')
    parser.add_argument('--tree-num-max', type=int, default=50,
                       help='最大树数量')
    parser.add_argument('--entities-file-name', type=str, default="entities_file",
                       help='实体文件名（不含.csv扩展名）')
    parser.add_argument('--search-method', type=int, default=0,
                       choices=[0, 1, 2, 5, 7, 8, 9],
                       help='搜索方法: 0 for vec-db only (standard RAG), 1 for BFS, 2 for BloomFilter, 5 for improved BloomFilter, 7 for Cuckoo Filter, 8 for ANN-Tree, 9 for ANN-Graph')
    parser.add_argument('--node-num-max', type=int, default=2000000,
                       help='最大节点数')
    parser.add_argument('--max-hierarchy-depth', type=int, default=3,
                       help='最大层次深度（用于Cuckoo Filter Abstract RAG）')
    parser.add_argument('--chunks-per-node', type=int, default=5,
                       help='固定窗口兼容模式大小（论文默认5；自适应模式将其作为兼容参数）')
    parser.add_argument('--max-samples', type=int, default=None,
                       help='最大测试样本数（用于快速测试）')
    parser.add_argument('--output', type=str, default=None,
                       help='结果输出路径')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Checkpoint文件路径（用于断点续传，默认与output相同）')
    parser.add_argument('--no-resume', action='store_true',
                       help='不从checkpoint恢复，重新开始')
    parser.add_argument('--max-workers', type=int, default=30,
                       help='并行处理的线程数（默认10）')
    
    args = parser.parse_args()
    
    # 加载数据集
    print(f"加载数据集: {args.dataset}")
    dataset = load_json_dataset(args.dataset)
    
    if not dataset:
        print(f"✗ 无法加载数据集: {args.dataset}")
        return
    
    print(f"✓ 成功加载 {len(dataset)} 条数据\n")
    
    # 创建runner
    runner = BenchmarkRunner(
        vec_db_key=args.vec_db_key,
        tree_num_max=args.tree_num_max,
        entities_file_name=args.entities_file_name,
        search_method=args.search_method,
        node_num_max=args.node_num_max,
        max_hierarchy_depth=args.max_hierarchy_depth,
        chunks_per_node=args.chunks_per_node
    )
    
    # 确定输出路径和checkpoint路径
    if args.output:
        output_path = args.output
    else:
        # 默认输出路径
        dataset_name = Path(args.dataset).stem
        output_path = f"./benchmark/results/{dataset_name}_results_{args.search_method}.json"
    
    checkpoint_path = args.checkpoint if args.checkpoint else output_path
    resume = not args.no_resume
    
    # 运行测试（支持断点续传和并行处理）
    results = runner.run_dataset(
        dataset, 
        max_samples=args.max_samples,
        checkpoint_path=checkpoint_path,
        resume=resume,
        max_workers=args.max_workers
    )
    
    # 保存最终结果
    runner.save_results(results, output_path)


if __name__ == "__main__":
    main()

