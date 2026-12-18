#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
为DART和MedQA构建AbstractForest和更新Cuckoo Filter
1. 提取chunks（如果还没有）
2. 提取实体（使用spacy）
3. 构建向量数据库（如果还没有）
4. 从向量数据库加载abstracts，按source_file分组
5. 为每个txt文件构建一个AbstractTree（使用LLM建立层级关系）
6. 构建AbstractForest
7. 建立entity→abstract映射并更新Cuckoo Filter
"""

import os
import sys
import shutil
from dotenv import load_dotenv
from rag_base.build_index import load_vec_db, build_index_on_chunks, collect_chunks_from_file, collect_chunks_from_dir
from trag_tree import build
from benchmark.extract_entities_and_chunks import build_entities_file_from_dataset
from build_forest_from_new_data import convert_entities_txt_to_csv

# 在程序开始时加载并检查API key
def check_and_display_api_key():
    """加载并显示API key信息"""
    # 加载.env文件
    load_dotenv()
    
    # 获取API配置
    api_key = os.environ.get("ARK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("BASE_URL") or "https://ark.cn-beijing.volces.com/api/v3"
    model_name = os.environ.get("MODEL_NAME") or "ge2.5-pro"
    
    print("=" * 80)
    print("API配置检查")
    print("=" * 80)
    
    if api_key:
        # 显示API key的部分信息（前10个字符 + ... + 后4个字符）
        masked_key = f"{api_key[:10]}...{api_key[-4:]}" if len(api_key) > 14 else api_key[:10] + "..."
        print(f"✓ API Key已加载: {masked_key}")
    else:
        print("✗ API Key未找到（ARK_API_KEY或OPENAI_API_KEY）")
        print("  提示：请在.env文件中设置API key")
    
    print(f"  Base URL: {base_url}")
    print(f"  Model Name: {model_name}")
    print("=" * 80)
    print()
    
    return api_key, base_url, model_name

def infer_chunks_per_node_from_vec_db(vec_db, table_name):
    """
    从向量数据库中推断chunks_per_node的值
    通过检查tree_node的chunk_ids列表长度来推断
    """
    try:
        all_data = vec_db.extract_data(table_name)
        chunk_counts = []  # 存储每个tree_node对应的chunk数量
        
        for vec, metadata in all_data:
            meta_dict = dict(metadata)
            if meta_dict.get("type") == "tree_node":
                chunk_ids_str = meta_dict.get("chunk_ids", "")
                if chunk_ids_str:
                    try:
                        # 解析chunk_ids
                        import ast
                        if chunk_ids_str.startswith('['):
                            chunk_ids = ast.literal_eval(chunk_ids_str)
                        else:
                            chunk_ids = [int(x.strip()) for x in chunk_ids_str.split(',') if x.strip().isdigit()]
                        
                        if chunk_ids:
                            chunk_counts.append(len(chunk_ids))
                    except:
                        pass
        
        # 如果找到了chunk_counts，使用最常见的值（mode）
        if chunk_counts:
            from collections import Counter
            counter = Counter(chunk_counts)
            most_common = counter.most_common(1)[0]
            inferred = most_common[0]
            print(f"  ✓ 从向量数据库推断出 chunks_per_node = {inferred} (出现{most_common[1]}次)")
            return inferred
        
        # 如果无法推断，返回None
        print(f"  ⚠ 无法从向量数据库推断chunks_per_node，将使用论文默认值5")
        return None
    except Exception as e:
        print(f"  ⚠ 推断chunks_per_node时出错: {e}，将使用论文默认值5")
        return None

def build_forest_for_dataset(dataset_name, vec_db_key, source_path, dataset_type, chunks_file, entities_txt, entities_csv, chunks_per_node=None):
    """
    为指定数据集构建AbstractForest
    """
    print("=" * 80)
    print(f"{dataset_name}: 构建AbstractForest和更新Cuckoo Filter")
    print("=" * 80)
    print()
    
    base_dir = os.getcwd()
    extracted_data_dir = os.path.join(base_dir, "extracted_data")
    
    # 步骤1: 提取chunks（如果还没有）
    print("步骤1: 提取chunks...")
    print(f"  源文件: {source_path}")
    
    if not os.path.exists(source_path):
        print(f"  ✗ 错误: 源文件不存在: {source_path}")
        return False
    
    chunks = []
    file_chunks_map = None
    
    if os.path.exists(chunks_file):
        print(f"  ✓ Chunks文件已存在: {chunks_file}")
        # 直接按 # Chunk 标记读取，不要重新分割（与extract_entities_and_chunks.py保持一致）
        chunks = []
        with open(chunks_file, 'r', encoding='utf-8') as f:
            current_chunk_lines = []
            for line in f:
                stripped = line.strip()
                if stripped.startswith("# Chunk"):
                    if current_chunk_lines:
                        chunk_text = "\n".join(current_chunk_lines).strip()
                        if chunk_text:
                            chunks.append(chunk_text)
                        current_chunk_lines = []
                else:
                    current_chunk_lines.append(line.rstrip('\n'))
            if current_chunk_lines:
                chunk_text = "\n".join(current_chunk_lines).strip()
                if chunk_text:
                    chunks.append(chunk_text)
        print(f"  ✓ 读取了 {len(chunks):,} 个chunks")
        # 从metadata JSON文件读取file_chunks_map
        file_chunks_map = None
        metadata_file = chunks_file.replace('.txt', '_metadata.json')
        if os.path.exists(metadata_file):
            import json
            try:
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                    file_chunks_map = metadata.get('file_chunks_map')
                    if file_chunks_map:
                        print(f"  ✓ 从metadata文件恢复了file_chunks_map")
            except Exception as e:
                print(f"  ⚠ 无法读取metadata文件: {e}")
    else:
        print(f"  正在从源文件提取chunks...")
        if os.path.isdir(source_path):
            chunks = collect_chunks_from_dir(source_path)
            # 从模块级变量获取file_chunks_map
            if hasattr(collect_chunks_from_dir, '_file_chunks_map'):
                file_chunks_map = collect_chunks_from_dir._file_chunks_map.get(source_path)
            else:
                file_chunks_map = None
        else:
            chunks = collect_chunks_from_file(source_path)
            # 从模块级变量获取file_chunks_map
            if hasattr(collect_chunks_from_file, '_file_chunks_map'):
                file_chunks_map = collect_chunks_from_file._file_chunks_map.get(source_path)
            else:
                file_chunks_map = None
        
        # 保存chunks
        os.makedirs(os.path.dirname(chunks_file) or '.', exist_ok=True)
        with open(chunks_file, 'w', encoding='utf-8') as f:
            for i, chunk in enumerate(chunks):
                f.write(f"# Chunk {i}\n{chunk}\n\n")
        
        print(f"  ✓ 提取了 {len(chunks):,} 个chunks")
    
    if not chunks:
        print(f"  ✗ 错误: 没有提取到chunks")
        return False
    
    print()
    
    # 步骤2: 提取实体（使用spacy）
    print("步骤2: 提取实体（使用spacy NER）...")
    
    # 检查实体文件是否已存在
    txt_exists = os.path.exists(entities_txt)
    csv_exists = os.path.exists(entities_csv)
    
    if txt_exists and csv_exists:
        # 两个文件都存在，跳过所有步骤
        print(f"  ✓ 实体文件已存在，跳过提取和转换步骤")
        print(f"    - 实体列表文件: {entities_txt}")
        print(f"    - 实体CSV文件: {entities_csv}")
        
        # 统计实体数量
        with open(entities_txt, 'r', encoding='utf-8') as f:
            entity_count = sum(1 for line in f if line.strip())
        print(f"  ✓ 使用现有实体文件，包含 {entity_count:,} 个唯一实体")
    elif txt_exists and not csv_exists:
        # 只有txt文件，只转换CSV
        print(f"  ✓ 实体列表文件已存在: {entities_txt}")
        print(f"  ⚠ CSV文件不存在，开始转换...")
        
        # 统计实体数量
        with open(entities_txt, 'r', encoding='utf-8') as f:
            entity_count = sum(1 for line in f if line.strip())
        print(f"  ✓ 使用现有实体列表文件，包含 {entity_count:,} 个唯一实体")
        
        # 转换实体文件格式为CSV
        print(f"  正在转换实体文件为CSV格式...")
        convert_entities_txt_to_csv(entities_txt, entities_csv)
        if os.path.exists(entities_csv):
            print(f"  ✓ 实体CSV文件已生成: {entities_csv}")
        else:
            print(f"  ✗ 错误: 实体CSV文件未生成")
            return False
    else:
        # 实体文件不存在，需要提取
        print(f"  实体文件不存在，开始提取...")
        
        # 使用spacy提取实体
        print(f"  正在使用spacy NER提取实体...")
        entities_output_path = entities_txt.replace('_entities_list.txt', '_entities_file.csv')
        entities_file = build_entities_file_from_dataset(
            chunks_file,
            entities_output_path,
            dataset_type=dataset_type,
            chunks=chunks
        )
        
        # 确保实体文件在正确位置
        if entities_file and os.path.exists(entities_file):
            if entities_file != entities_txt:
                os.makedirs(os.path.dirname(entities_txt) or '.', exist_ok=True)
                if os.path.exists(entities_txt):
                    os.remove(entities_txt)
                shutil.move(entities_file, entities_txt)
                print(f"  ✓ 实体文件已移动到: {entities_txt}")
        
        if not os.path.exists(entities_txt):
            print(f"  ✗ 错误: 实体文件未生成: {entities_txt}")
            return False
        
        # 统计实体数量
        with open(entities_txt, 'r', encoding='utf-8') as f:
            entity_count = sum(1 for line in f if line.strip())
        print(f"  ✓ 提取了 {entity_count:,} 个唯一实体")
        
        # 转换实体文件格式为CSV
        print(f"  正在转换实体文件为CSV格式...")
        convert_entities_txt_to_csv(entities_txt, entities_csv)
        if os.path.exists(entities_csv):
            print(f"  ✓ 实体CSV文件已生成: {entities_csv}")
        else:
            print(f"  ✗ 错误: 实体CSV文件未生成")
            return False
    
    print()
    
    # 步骤3: 构建向量数据库（如果还没有）
    print("步骤3: 构建向量数据库...")
    vec_db_path = f"vec_db_cache/{vec_db_key}.db"
    
    if os.path.exists(vec_db_path):
        print(f"  ✓ 向量数据库已存在: {vec_db_path}")
        vec_db = load_vec_db(vec_db_key, "vec_db_cache/")
        
        # 检查数据库内容
        from rag_base import build_index
        db_id = id(vec_db)
        table_name = None
        # 尝试从load_vec_db的map获取表名
        if hasattr(build_index.load_vec_db, '_db_table_map'):
            table_name = build_index.load_vec_db._db_table_map.get(db_id)
        if not table_name:
            keys = vec_db.get_all_keys()
            table_name = keys[0] if keys else "default_table"
            # 保存表名到map，供后续使用
            if not hasattr(build_index.load_vec_db, '_db_table_map'):
                build_index.load_vec_db._db_table_map = {}
            build_index.load_vec_db._db_table_map[db_id] = table_name
        
        try:
            all_data = vec_db.extract_data(table_name)
            chunks_in_db = sum(1 for vec, meta in all_data if dict(meta).get("type") == "raw_chunk")
            abstracts_in_db = sum(1 for vec, meta in all_data if dict(meta).get("type") == "tree_node")
            
            print(f"  ✓ 向量数据库包含:")
            print(f"    - Chunks: {chunks_in_db:,} 个")
            print(f"    - Abstracts: {abstracts_in_db:,} 个")
            
            if chunks_in_db != len(chunks):
                print(f"  ⚠ 警告: 数据库中的chunks数量({chunks_in_db:,})与文件中的({len(chunks):,})不匹配")
                print(f"  ⚠ 但不会重新构建数据库（避免重新生成abstracts），请手动删除数据库文件以重新构建")
                # 不再自动删除和重建，避免重新生成abstracts
                # 如果确实需要重建，用户可以手动删除数据库文件
            else:
                print(f"  ✓ Chunks数量匹配")
            
            # 检查abstracts是否已存在，如果存在则不需要重新生成
            if abstracts_in_db > 0:
                print(f"  ✓ Abstracts已存在，将直接使用现有数据库，不会重新生成abstracts")
        except Exception as e:
            print(f"  ⚠ 警告: 无法读取向量数据库: {e}")
            print(f"  正在重新构建向量数据库...")
            # 删除旧的数据库
            if os.path.isdir(vec_db_path):
                shutil.rmtree(vec_db_path)
            else:
                if os.path.exists(vec_db_path):
                    os.remove(vec_db_path)
            vec_db = None
    else:
        vec_db = None
    
    if vec_db is None:
        print(f"  正在构建向量数据库...")
        os.makedirs("vec_db_cache", exist_ok=True)
        # 传递chunks_per_node参数，确保使用正确的值
        # 如果未指定，使用论文中的固定窗口n=5。
        actual_chunks_per_node = chunks_per_node if chunks_per_node is not None else 5
        print(f"  使用chunks_per_node: {actual_chunks_per_node}")
        vec_db = build_index_on_chunks(chunks, target_dir=vec_db_path, file_chunks_map=file_chunks_map, chunks_per_node=actual_chunks_per_node)
        print(f"  ✓ 向量数据库构建完成: {vec_db_path}")
    
    # 获取表名
    from rag_base import build_index
    db_id = id(vec_db)
    table_name = None
    if hasattr(build_index.load_vec_db, '_db_table_map'):
        table_name = build_index.load_vec_db._db_table_map.get(db_id)
    if not table_name:
        keys = vec_db.get_all_keys()
        table_name = keys[0] if keys else "default_table"
    
    print(f"  使用表名: {table_name}")
    
    # 检查向量数据库中的abstracts
    print(f"  正在检查向量数据库内容...")
    try:
        all_data = vec_db.extract_data(table_name)
        chunks_in_db = sum(1 for vec, meta in all_data if dict(meta).get("type") == "raw_chunk")
        abstracts_in_db = sum(1 for vec, meta in all_data if dict(meta).get("type") == "tree_node")
    except Exception as e:
        print(f"  ✗ 错误: 无法读取向量数据库: {e}")
        return False
    
    print(f"  ✓ 向量数据库包含:")
    print(f"    - Chunks: {chunks_in_db:,} 个")
    print(f"    - Abstracts: {abstracts_in_db:,} 个")
    
    if abstracts_in_db == 0:
        print(f"  ✗ 错误: 向量数据库中没有abstracts，需要先生成abstracts")
        return False
    
    # 推断chunks_per_node（如果未提供）
    if chunks_per_node is None:
        print(f"\n  正在推断chunks_per_node...")
        inferred_chunks_per_node = infer_chunks_per_node_from_vec_db(vec_db, table_name)
        chunks_per_node = inferred_chunks_per_node if inferred_chunks_per_node is not None else 5
    else:
        print(f"\n  使用指定的chunks_per_node: {chunks_per_node}")
    
    print()
    
    # 步骤4: 构建AbstractForest（按source_file分组，每个txt一个tree）
    print("步骤4: 构建AbstractForest（按source_file分组，每个txt文件一个tree）...")
    
    # 读取实体列表
    entities_list = []
    if os.path.exists(entities_txt):
        with open(entities_txt, 'r', encoding='utf-8') as f:
            for line in f:
                entity = line.strip()
                if entity:
                    entities_list.append(entity)
    else:
        print(f"  ✗ 错误: 实体列表文件不存在: {entities_txt}")
        return False
    
    print(f"  实体列表: {len(entities_list):,} 个实体")
    
    # 步骤4: 检查AbstractForest缓存
    print(f"\n步骤4: 检查AbstractForest缓存...")
    cache_dir = "abstract_forest_cache"
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"abstract_forest_{vec_db_key}.pkl")
    
    import pickle
    abstract_forest = None
    entity_to_abstract_map = None
    entity_abstract_address_map = None
    abstract_forest_only = False  # 标记是否只有AbstractForest缓存
    
    # 检查缓存是否存在
    if os.path.exists(cache_file):
        try:
            print(f"  ✓ 发现缓存文件: {cache_file}")
            print(f"  正在加载AbstractForest缓存...")
            with open(cache_file, 'rb') as f:
                cached_data = pickle.load(f)
            
            abstract_forest = cached_data.get('abstract_forest')
            entity_to_abstract_map = cached_data.get('entity_to_abstract_map')
            entity_abstract_address_map = cached_data.get('entity_abstract_address_map')
            abstract_forest_only = cached_data.get('abstract_forest_only', False)
            
            if abstract_forest:
                total_abstracts = sum(len(tree.get_all_nodes()) for tree in abstract_forest)
                
                if abstract_forest_only:
                    # 只有AbstractForest的缓存，需要继续匹配实体
                    print(f"  ✓ AbstractForest缓存加载成功（只有AbstractForest，需要继续匹配实体）:")
                    print(f"    - AbstractTree数量: {len(abstract_forest)}")
                    print(f"    - 总abstracts数量: {total_abstracts:,}")
                    print(f"  → 使用缓存的AbstractForest，继续匹配实体...")
                    # 继续执行，但跳过重新构建AbstractForest
                elif entity_to_abstract_map is not None:
                    # 完整缓存，包含entity映射
                    total_entity_mappings = sum(len(nodes) for nodes in entity_to_abstract_map.values()) if entity_to_abstract_map else 0
                    
                    print(f"  ✓ AbstractForest缓存加载成功（完整缓存）:")
                    print(f"    - AbstractTree数量: {len(abstract_forest)}")
                    print(f"    - 总abstracts数量: {total_abstracts:,}")
                    print(f"    - 实体映射数量: {total_entity_mappings:,}")
                    print(f"    - 有映射的实体数量: {sum(1 for nodes in entity_to_abstract_map.values() if nodes) if entity_to_abstract_map else 0}")
                    print(f"  → 跳过重新构建，直接使用缓存的AbstractForest")
                else:
                    print(f"  ⚠ 缓存文件存在但entity映射为空，将重新匹配实体...")
                    # abstract_forest存在但entity映射为空，继续执行匹配实体
            else:
                print(f"  ⚠ 缓存文件存在但数据不完整，将重新构建...")
                abstract_forest = None
        except Exception as e:
            print(f"  ⚠ 加载缓存失败: {e}，将重新构建...")
            abstract_forest = None
    
    # 如果缓存不存在或加载失败，或者只有AbstractForest缓存，需要构建或继续匹配
    if abstract_forest is None or abstract_forest_only or (entity_to_abstract_map is None or len(entity_to_abstract_map) == 0):
        if abstract_forest is None:
            print(f"\n  缓存不存在或无效，正在构建AbstractForest（使用LLM建立层级关系）...")
            # 传入缓存文件路径，让函数在构建完AbstractForest后立即保存
            abstract_forest, entity_to_abstract_map, entity_abstract_address_map = build.build_abstract_forest_and_entity_mapping(
                vec_db,
                entities_list,
                table_name=table_name,
                cache_file_path=cache_file,  # 传入缓存路径，让函数自动保存
                existing_abstract_forest=None,
                chunks_per_node=chunks_per_node
            )
        else:
            print(f"\n  使用缓存的AbstractForest，继续匹配实体...")
            # 传入已有的AbstractForest，只执行匹配实体步骤
            abstract_forest, entity_to_abstract_map, entity_abstract_address_map = build.build_abstract_forest_and_entity_mapping(
                vec_db,
                entities_list,
                table_name=table_name,
                cache_file_path=cache_file,  # 传入缓存路径，让函数自动保存
                existing_abstract_forest=abstract_forest,  # 传入已有的AbstractForest
                chunks_per_node=chunks_per_node
            )
        
        total_abstracts = sum(len(tree.get_all_nodes()) for tree in abstract_forest)
        total_entity_mappings = sum(len(nodes) for nodes in entity_to_abstract_map.values()) if entity_to_abstract_map else 0
        
        print(f"  ✓ AbstractForest构建/匹配完成:")
        print(f"    - AbstractTree数量: {len(abstract_forest)}")
        print(f"    - 总abstracts数量: {total_abstracts:,}")
        print(f"    - 实体映射数量: {total_entity_mappings:,}")
        print(f"    - 有映射的实体数量: {sum(1 for nodes in entity_to_abstract_map.values() if nodes) if entity_to_abstract_map else 0}")
        
        # 注意：缓存已经在build_abstract_forest_and_entity_mapping函数内部保存了
        print(f"  ✓ AbstractForest缓存已自动保存: {cache_file}")
    
    print()
    print("=" * 80)
    print(f"{dataset_name}构建完成！")
    print("=" * 80)
    print()
    print("总结:")
    print(f"  - Chunks: {len(chunks):,} 个")
    print(f"  - 实体: {entity_count:,} 个")
    print(f"  - Abstracts: {abstracts_in_db:,} 个（向量数据库中）")
    print(f"  - AbstractTrees: {len(abstract_forest)} 个")
    print(f"  - 总AbstractNodes: {total_abstracts:,} 个")
    print(f"  - 实体映射: {total_entity_mappings:,} 个")
    print("=" * 80)
    
    return True

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="为DART、MedQA或aa_lcr构建AbstractForest和更新Cuckoo Filter",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 构建DART数据集
  python build_dart_medqa_forest.py --dataset-type dart
  
  # 构建MedQA数据集
  python build_dart_medqa_forest.py --dataset-type medqa
  
  # 构建aa_lcr数据集
  python build_dart_medqa_forest.py --dataset-type aa_lcr
        """
    )
    
    parser.add_argument('--dataset-type', type=str, 
                       choices=['dart', 'medqa', 'aa_lcr'],
                       required=True,
                       help='数据集类型')
    
    args = parser.parse_args()
    
    # 在程序开始时检查并显示API key
    check_and_display_api_key()
    
    base_dir = os.getcwd()
    extracted_data_dir = os.path.join(base_dir, "extracted_data")
    
    # 根据dataset_type选择对应的数据集配置
    if args.dataset_type == "dart":
        datasets = [{
            "name": "DART",
            "vec_db_key": "dart",
            "source": "datasets/unified/dart-v1.1.1-full-dev.json",
            "dataset_type": "dart",
            "chunks_file": os.path.join(extracted_data_dir, "dart_chunks.txt"),
            "entities_txt": os.path.join(extracted_data_dir, "dart_entities_list.txt"),
            "entities_csv": os.path.join(base_dir, "dart_entities_file.csv"),
        }]
    elif args.dataset_type == "medqa":
        datasets = [{
            "name": "MedQA",
            "vec_db_key": "medqa",
            "source": "datasets/unified/Med_data_clean/textbooks/en",  # 使用英文textbooks
            "dataset_type": "medqa",
            "chunks_file": os.path.join(extracted_data_dir, "medqa_chunks.txt"),
            "entities_txt": os.path.join(extracted_data_dir, "medqa_entities_list.txt"),
            "entities_csv": os.path.join(base_dir, "medqa_entities_file.csv"),
        }]
    elif args.dataset_type == "aa_lcr":
        datasets = [{
            "name": "aa_lcr",
            "vec_db_key": "lcr",  # 注意：vec_db_key使用aalcr（与extract_entities_and_chunks.py保持一致）
            "source": "datasets/unified/lcr",  # aa_lcr数据集的根目录
            "dataset_type": "aa_lcr",
            "chunks_file": os.path.join(extracted_data_dir, "lcr_chunks.txt"),  # 注意：实际文件名是lcr_chunks.txt
            "entities_txt": os.path.join(extracted_data_dir, "aalcr_entities_list.txt"),
            "entities_csv": os.path.join(base_dir, "aalcr_entities_file.csv"),
            "chunks_per_node": 5,  # aa_lcr使用5个chunks per node
        }]
    else:
        print(f"✗ 错误: 不支持的数据集类型: {args.dataset_type}")
        return False
    
    results = {}
    
    for dataset in datasets:
        print()
        print()
        success = build_forest_for_dataset(
            dataset["name"],
            dataset["vec_db_key"],
            dataset["source"],
            dataset["dataset_type"],
            dataset["chunks_file"],
            dataset["entities_txt"],
            dataset["entities_csv"],
            chunks_per_node=dataset.get("chunks_per_node")  # 传递chunks_per_node参数
        )
        results[dataset["name"]] = success
    
    print()
    print()
    print("=" * 80)
    print("构建结果总结")
    print("=" * 80)
    for name, success in results.items():
        status = "✓ 成功" if success else "✗ 失败"
        print(f"  {name}: {status}")
    print("=" * 80)
    
    return all(results.values())

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

