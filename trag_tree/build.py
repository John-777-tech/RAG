# -*- encoding:utf-8 -*-

from trag_tree.abstract_tree import AbstractTree
from trag_tree.abstract_node import AbstractNode
import csv
import pickle
from trag_tree import hash
import os
from rag_base.bridge_enhancements import (
    BRIDGE_INDEX_VERSION,
    BridgeConfig,
    compute_entity_abstract_scores,
)


def get_dump_file_path1(tree_num_max, entities_file_name, node_num_max):
    return f"./entity_forest_cache/forest_nlp_entities_file_{entities_file_name}_tree_num_{tree_num_max}_node_num_{node_num_max}_bf1.pkl"

def get_dump_file_path2(tree_num_max, entities_file_name, node_num_max):
    return f"./entity_forest_cache/forest_nlp_entities_file_{entities_file_name}_tree_num_{tree_num_max}_node_num_{node_num_max}_bf2.pkl"

def get_dump_file_path3(tree_num_max, entities_file_name, node_num_max):
    return f"./entity_forest_cache/forest_nlp_entities_file_{entities_file_name}_tree_num_{tree_num_max}_node_num_{node_num_max}_bf_cpp.pkl"
    

def build_forest(tree_num_max=30, entities_file_name="entities_file", search_method=1, node_num_max=1000):
    # Legacy baseline dependencies are imported only for legacy forest modes.
    from entity import ruler
    from trag_tree import EntityTree

    if search_method == 5:
        dump_file_path = get_dump_file_path2(tree_num_max, entities_file_name, node_num_max)
    # elif search_method == 6:
    #     dump_file_path = get_dump_file_path3(tree_num_max, entities_file_name)
    else:
        dump_file_path = get_dump_file_path1(tree_num_max, entities_file_name, node_num_max)

    if search_method != 6 and os.path.exists(dump_file_path):
        print(f"Loading cached forest and nlp from {dump_file_path}...")
        with open(dump_file_path, 'rb') as f:
            forest, nlp = pickle.load(f)

        # Cuckoo filter (search_method == 7) - initialize filter even when loading from cache
        if search_method == 7:
            # Count entities from forest to estimate size
            entities_count = 0
            try:
                for tree in forest:
                    if hasattr(tree, 'all_nodes'):
                        entities_count += len(tree.all_nodes)
            except:
                pass
            # Use a safe default if we can't count
            if entities_count == 0:
                entities_count = 100000
            hash.change_filter(entities_count)
        
        return forest, nlp
    
    rel = []
    entities_list = set()
    with open(entities_file_name+".csv", "r", encoding='utf-8') as csvfile:
        csvreader = csv.reader(csvfile, delimiter=',')
        for row in csvreader:
            if len(row) >= 2:
                rel.append({'subject': row[0].strip(), 'object': row[1].strip()})
                entities_list.add(row[0].strip())
                entities_list.add(row[1].strip())

    # 根据实体文件名判断语言：medqa/dart/triviaqa是英文，其他默认中文
    language = "en" if any(x in entities_file_name.lower() for x in ["medqa", "dart", "triviaqa", "aeslc"]) else "zh"
    nlp = ruler.enhance_spacy(list(entities_list), language=language)

    # Cuckoo filter (search_method == 7) - initialize filter
    if search_method == 7:
        hash.change_filter(len(entities_list))

    data = []
    root_list = set()
    out_degree = set()
    forest = []

    for dependency in rel:
        data.append([dependency['subject'].lower().strip(), dependency['object'].lower().strip()])
        out_degree.add(dependency['subject'].lower().strip())

    for edge in data:
        if edge[1] not in out_degree:
            root_list.add(edge[1])

    success_num = 0
    count_num = 0
    for root in root_list:
        # print("build tree...")
        new_tree = EntityTree(root, data, search_method)
        
        node_num = new_tree.bfs_count()
        # print(f"tree: {success_num+1}  node_num: {node_num} head: {new_tree.get_root().get_entity()}")
        if node_num+count_num > node_num_max:
            break
        count_num += node_num
        
        forest.append(new_tree)
        success_num += 1
        if success_num > tree_num_max:
            break
    
    print(f"tree num: {success_num}")
    print(f"node num: {count_num}")
    
    if search_method != 6:
        with open(dump_file_path, 'wb') as f:
            pickle.dump((forest, nlp), f)

    return forest, nlp


def get_all_abstracts_from_vec_db(vec_db, table_name=None):
    """
    从向量数据库读取所有abstracts (tree_nodes)
    
    Args:
        vec_db: 向量数据库实例
        table_name: 表名，如果为None则自动获取
        
    Returns:
        List of abstract metadata dictionaries
    """
    if table_name is None:
        keys = vec_db.get_all_keys()
        table_name = keys[0] if keys else "default_table"
    
    abstracts = []
    try:
        # 使用extract_data获取所有数据
        all_data = vec_db.extract_data(table_name)
        for vec, metadata in all_data:
            meta_dict = dict(metadata)
            if meta_dict.get("type") == "tree_node":
                abstracts.append(meta_dict)
    except Exception as e:
        print(f"Warning: Failed to extract abstracts from vector database: {e}")
        # Fallback: 使用搜索方法（但这个方法不够完整）
        pass
    
    return abstracts


def build_abstract_forest_and_entity_mapping(
    vec_db,
    entities_list,
    table_name=None,
    cache_file_path=None,
    existing_abstract_forest=None,
    chunks_per_node=5,
    force_rebuild_abstractForest=False,
    entity_nlp=None,
):
    # force_rebuild_abstractForest = True
    """
    构建AbstractForest（多个AbstractTree）和Entity到Abstract的映射
    
    策略：
    - 按文件（source_file）分组abstracts
    - 为每个文件构建一个AbstractTree
    - 返回一个AbstractForest（AbstractTree列表）
    
    Args:
        vec_db: 向量数据库实例
        entities_list: 实体列表
        table_name: 表名
        cache_file_path: 缓存文件路径（可选），如果提供，会在构建完AbstractForest后立即保存
        existing_abstract_forest: 已有的AbstractForest（可选），如果提供，跳过构建直接使用
        chunks_per_node: 每个AbstractNode对应的chunk数量，默认为5
        force_rebuild_abstractForest: 是否强制重建AbstractForest，即使提供了existing_abstract_forest，默认为False
        
    Returns:
        (abstract_forest, entity_to_abstract_map, entity_abstract_address_map)
        - abstract_forest: AbstractTree列表（森林）
        - entity_to_abstract_map: dict, {entity: [AbstractNode, ...]}
        - entity_abstract_address_map: dict, {entity: [abstract_address, ...]}
    """
    config = BridgeConfig.from_env()
    config.validate()

    # 如果提供了已有的AbstractForest且不强制重建，直接使用
    if existing_abstract_forest is not None and not force_rebuild_abstractForest:
        abstract_forest = existing_abstract_forest
        # 构建all_pair_id_to_node映射（用于后续匹配实体）
        all_pair_id_to_node = {}
        for tree in abstract_forest:
            for node in tree.get_all_nodes().values():
                all_pair_id_to_node[node.pair_id] = node
        print(f"✓ 使用已有的AbstractForest，包含 {len(abstract_forest)} 个AbstractTree")
        # 注意：使用已有AbstractForest时，仍需要执行后续的实体映射步骤
    else:
        if force_rebuild_abstractForest and existing_abstract_forest is not None:
            print("⚠ 强制重建AbstractForest，忽略已有的AbstractForest")
        # Step 1: 从向量数据库读取所有abstracts
        print("正在从向量数据库读取abstracts...")
        abstracts_metadata = get_all_abstracts_from_vec_db(vec_db, table_name)
        print(f"读取到 {len(abstracts_metadata)} 个abstracts")
        
        # Step 2: 按文件分组abstracts
        abstracts_by_file: dict[str, list] = {}  # {filename: [abstract_metadata, ...]}
        abstracts_no_file = []  # 没有文件来源的abstracts
        
        for meta in abstracts_metadata:
            # 优先使用subfolder_path分组（对于aa_lcr数据集）
            subfolder_path = meta.get("subfolder_path", "")
            source_file = meta.get("source_file", "")
            
            # 如果存在subfolder_path，使用subfolder_path作为分组key
            if subfolder_path:
                # 规范化 subfolder_path（确保使用系统路径分隔符）
                import os
                subfolder_path_norm = os.path.normpath(subfolder_path)
                # 使用subfolder_path作为分组key，格式：subfolder_path/source_file
                # 使用 os.path.join 确保路径分隔符正确
                if source_file:
                    group_key = os.path.join(subfolder_path_norm, source_file)
                else:
                    group_key = subfolder_path_norm
                if group_key not in abstracts_by_file:
                    abstracts_by_file[group_key] = []
                abstracts_by_file[group_key].append(meta)
            elif source_file:
                # 如果没有subfolder_path，使用source_file分组
                if source_file not in abstracts_by_file:
                    abstracts_by_file[source_file] = []
                abstracts_by_file[source_file].append(meta)
            else:
                abstracts_no_file.append(meta)
        
        # 如果没有文件分组信息，将所有abstracts作为一个组
        if not abstracts_by_file and abstracts_no_file:
            abstracts_by_file["default"] = abstracts_no_file
            abstracts_no_file = []
        
        # 如果某个组的abstracts数量超过限制，按大小分割成多棵树（构建森林）
        # 每棵树最多包含 MAX_ABSTRACTS_PER_TREE 个abstracts，以提升性能和层次结构的合理性
        MAX_ABSTRACTS_PER_TREE = 1000  # 每棵树最多1000个abstracts
        
        # 检查所有组，如果超过限制则分割
        new_abstracts_by_file = {}
        for filename, file_abstracts in abstracts_by_file.items():
            if len(file_abstracts) > MAX_ABSTRACTS_PER_TREE:
                print(f"检测到组 '{filename}' 包含 {len(file_abstracts)} 个abstracts，超过 {MAX_ABSTRACTS_PER_TREE}，将分割成多棵树构建森林...")
                # 按pair_id排序，确保相邻的abstracts在同一棵树中
                try:
                    file_abstracts.sort(key=lambda x: int(x.get("pair_id", 0)) if x.get("pair_id") else 0)
                except:
                    pass
                
                # 分割成多个组
                num_trees = (len(file_abstracts) + MAX_ABSTRACTS_PER_TREE - 1) // MAX_ABSTRACTS_PER_TREE
                split_groups = []
                for i in range(num_trees):
                    start_idx = i * MAX_ABSTRACTS_PER_TREE
                    end_idx = min((i + 1) * MAX_ABSTRACTS_PER_TREE, len(file_abstracts))
                    split_groups.append(file_abstracts[start_idx:end_idx])
                
                # 特殊处理：如果最后一组的数量小于每组最大数量的一半，并入前一组
                if len(split_groups) > 1:
                    last_group = split_groups[-1]
                    if len(last_group) < MAX_ABSTRACTS_PER_TREE // 2:
                        print(f"  最后一组只有 {len(last_group)} 个abstracts（小于 {MAX_ABSTRACTS_PER_TREE // 2}），将并入前一组...")
                        # 将最后一组合并到前一组
                        split_groups[-2].extend(last_group)
                        split_groups.pop()  # 移除最后一组
                        num_trees = len(split_groups)  # 更新树的数量
                
                # 为每个分组创建树
                for i, group in enumerate(split_groups):
                    tree_name = f"{filename}_tree_{i+1}_of_{num_trees}" if filename != "default" else f"tree_{i+1}_of_{num_trees}"
                    new_abstracts_by_file[tree_name] = group
                    print(f"  分组 {tree_name}: {len(group)} 个abstracts (pair_id范围: {group[0].get('pair_id', 'N/A')} - {group[-1].get('pair_id', 'N/A')})")
            else:
                # 不超过限制，直接使用原组
                new_abstracts_by_file[filename] = file_abstracts
        
        abstracts_by_file = new_abstracts_by_file
        
        print(f"按文件/source分组：{len(abstracts_by_file)} 个组（每个组将构建一棵树），{len(abstracts_no_file)} 个未分组abstracts")
        
        # Step 3: 为每个文件构建AbstractTree（并发模式）
        abstract_forest = []  # AbstractTree列表
        all_pair_id_to_node = {}  # 全局pair_id到node的映射
        file_to_tree_map = {}  # 文件到AbstractTree的映射
        
        def build_tree_for_file(filename, file_abstracts):
            """为单个文件构建AbstractTree（用于并发执行）"""
            print(f"正在为文件 '{filename}' 构建AbstractTree（{len(file_abstracts)} 个abstracts）...", flush=True)
            
            # 从第一个abstract的metadata中提取subfolder_path和source_file
            tree_subfolder_path = None
            tree_source_file = None
            if file_abstracts:
                first_meta = file_abstracts[0]
                tree_subfolder_path = first_meta.get("subfolder_path", "")
                tree_source_file = first_meta.get("source_file", "")
            
            # 创建该文件的AbstractNode列表
            file_abstract_nodes = []
            file_pair_id_to_node = {}
            
            for meta in file_abstracts:
                pair_id_str = meta.get("pair_id", "")
                if not pair_id_str:
                    continue
                
                try:
                    pair_id = int(pair_id_str) if isinstance(pair_id_str, str) else pair_id_str
                except:
                    continue
                
                # 解析chunk_ids
                chunk_ids_str = meta.get("chunk_ids", "")
                chunk_ids = []
                if chunk_ids_str:
                    try:
                        import ast
                        if chunk_ids_str.startswith('['):
                            chunk_ids = ast.literal_eval(chunk_ids_str)
                        else:
                            chunk_ids = [int(x.strip()) for x in chunk_ids_str.split(',') if x.strip().isdigit()]
                    except:
                        pass
                
                content = meta.get("content", meta.get("title", ""))
                
                # 创建AbstractNode
                node = AbstractNode(
                    pair_id=pair_id,
                    content=content,
                    chunk_ids=chunk_ids,
                    level=0,
                    is_internal=False,
                    metadata={
                        "subfolder_path": meta.get("subfolder_path", ""),
                        "source_file": meta.get("source_file", ""),
                        "source_id": meta.get("source_id", ""),
                        "entity_importance": meta.get("entity_importance"),
                    },
                )
                file_abstract_nodes.append(node)
                file_pair_id_to_node[pair_id] = node
            
            # 为该文件构建AbstractTree（使用LLM建立层级关系）
            file_abstract_tree = None
            if file_abstract_nodes:
                # 从环境变量获取模型名称，默认为ge2.5-pro
                import os
                model_name = os.environ.get("MODEL_NAME") or "ge2.5-pro"
                from rag_base.build_index import generate_abstract_with_llm

                def summarize_internal(child_contents):
                    from rag_base.entity_context import load_scorer
                    scorer = load_scorer(os.environ["BRIDGE_IMPORTANCE_MODEL"]) if config.contextual_fingerprints else None
                    return generate_abstract_with_llm(
                        child_contents,
                        model_name=model_name,
                        summary_kind="internal",
                        entity_priorities=scorer.rank_texts(child_contents, config.entity_score_threshold, config.entity_priority_limit) if scorer else None,
                    )

                file_abstract_tree = AbstractTree(
                    file_abstract_nodes,
                    build_hierarchy=True,
                    use_llm=True,
                    model_name=model_name,
                    branching_factor=config.hierarchy_branching_factor,
                    summary_fn=summarize_internal,
                )
                
                # 将subfolder_path和source_file保存到树的根节点
                if file_abstract_tree and file_abstract_tree.root:
                    if not hasattr(file_abstract_tree.root, 'meta'):
                        file_abstract_tree.root.meta = {}
                    if tree_subfolder_path:
                        file_abstract_tree.root.meta['subfolder_path'] = tree_subfolder_path
                    if tree_source_file:
                        file_abstract_tree.root.meta['source_file'] = tree_source_file
                
                print(f"✓ 文件 '{filename}' 的AbstractTree构建完成，包含 {len(file_abstract_nodes)} 个abstracts", flush=True)
                if tree_subfolder_path:
                    print(f"  - subfolder_path: {tree_subfolder_path}", flush=True)
            
            return filename, file_abstract_tree, file_pair_id_to_node
        
        # 使用并发模式构建多个文件的AbstractTree
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import os
        
        max_tree_workers = min(50, len(abstracts_by_file))  # 最多30个并发线程构建树
        
        if len(abstracts_by_file) > 1 and max_tree_workers > 1:
            print(f"使用并发模式构建 {len(abstracts_by_file)} 个AbstractTree（最大并发数: {max_tree_workers}）...", flush=True)
            
            # 尝试导入 tqdm 用于进度条
            try:
                from tqdm import tqdm
                use_tqdm = True
            except ImportError:
                use_tqdm = False
            
            # 创建进度条
            if use_tqdm:
                pbar = tqdm(total=len(abstracts_by_file), desc="构建AbstractTree", unit="tree")
            
            with ThreadPoolExecutor(max_workers=max_tree_workers) as executor:
                # 提交所有任务
                future_to_filename = {
                    executor.submit(build_tree_for_file, filename, file_abstracts): filename
                    for filename, file_abstracts in abstracts_by_file.items()
                }
                
                # 收集结果
                for future in as_completed(future_to_filename):
                    filename = future_to_filename[future]
                    try:
                        filename_result, file_abstract_tree, file_pair_id_to_node = future.result()
                        
                        if file_abstract_tree:
                            abstract_forest.append(file_abstract_tree)
                            file_to_tree_map[filename_result] = file_abstract_tree
                            
                            # 更新全局映射
                            for pair_id, node in file_pair_id_to_node.items():
                                all_pair_id_to_node[pair_id] = node
                        
                        # 更新进度条
                        if use_tqdm:
                            pbar.update(1)
                                
                    except Exception as e:
                        print(f"  ✗ 文件 '{filename}' 的AbstractTree构建失败: {e}", flush=True)
                        import traceback
                        traceback.print_exc()
                        # 即使失败也更新进度条
                        if use_tqdm:
                            pbar.update(1)
            
            # 关闭进度条
            if use_tqdm:
                pbar.close()

            strict_llm = os.getenv("BRIDGE_STRICT_LLM", "0").strip().lower() in {
                "1", "true", "yes", "on",
            }
            if strict_llm and len(abstract_forest) != len(abstracts_by_file):
                raise RuntimeError(
                    "Strict LLM mode refused a partial AbstractForest: "
                    f"built {len(abstract_forest)}/{len(abstracts_by_file)} trees"
                )
        else:
            # 串行模式（单个文件或禁用并发）
            # 尝试导入 tqdm 用于进度条
            try:
                from tqdm import tqdm
                use_tqdm = True
            except ImportError:
                use_tqdm = False
            
            # 创建进度条
            if use_tqdm:
                pbar = tqdm(total=len(abstracts_by_file), desc="构建AbstractTree", unit="tree")
            
            for filename, file_abstracts in abstracts_by_file.items():
                filename_result, file_abstract_tree, file_pair_id_to_node = build_tree_for_file(filename, file_abstracts)
                
                if file_abstract_tree:
                    abstract_forest.append(file_abstract_tree)
                    file_to_tree_map[filename_result] = file_abstract_tree
                    
                    # 更新全局映射
                    for pair_id, node in file_pair_id_to_node.items():
                        all_pair_id_to_node[pair_id] = node
                
                # 更新进度条
                if use_tqdm:
                    pbar.update(1)
            
            # 关闭进度条
            if use_tqdm:
                pbar.close()
            
            # 处理未分组的abstracts（如果有）
            if abstracts_no_file:
                print(f"正在为未分组的abstracts构建AbstractTree（{len(abstracts_no_file)} 个abstracts）...")
                no_file_abstract_nodes = []
                for meta in abstracts_no_file:
                    pair_id_str = meta.get("pair_id", "")
                    if not pair_id_str:
                        continue
                    try:
                        pair_id = int(pair_id_str) if isinstance(pair_id_str, str) else pair_id_str
                    except:
                        continue
                    chunk_ids_str = meta.get("chunk_ids", "")
                    chunk_ids = []
                    if chunk_ids_str:
                        try:
                            import ast
                            if chunk_ids_str.startswith('['):
                                chunk_ids = ast.literal_eval(chunk_ids_str)
                            else:
                                chunk_ids = [int(x.strip()) for x in chunk_ids_str.split(',') if x.strip().isdigit()]
                        except:
                            pass
                    content = meta.get("content", meta.get("title", ""))
                    node = AbstractNode(
                        pair_id=pair_id,
                        content=content,
                        chunk_ids=chunk_ids,
                        level=0,
                        is_internal=False,
                        metadata={
                            "subfolder_path": meta.get("subfolder_path", ""),
                            "source_file": meta.get("source_file", ""),
                        },
                    )
                    no_file_abstract_nodes.append(node)
                    all_pair_id_to_node[pair_id] = node
                
                if no_file_abstract_nodes:
                    # 从环境变量获取模型名称，默认为ge2.5-pro
                    import os
                    model_name = os.environ.get("MODEL_NAME") or "ge2.5-pro"
                    from rag_base.build_index import generate_abstract_with_llm

                    no_file_tree = AbstractTree(
                        no_file_abstract_nodes,
                        build_hierarchy=True,
                        use_llm=True,
                        model_name=model_name,
                        branching_factor=config.hierarchy_branching_factor,
                        summary_fn=lambda contents: generate_abstract_with_llm(
                            contents, model_name=model_name, summary_kind="internal"
                        ),
                    )
                    abstract_forest.append(no_file_tree)
                    print(f"✓ 未分组abstracts的AbstractTree构建完成，包含 {len(no_file_abstract_nodes)} 个abstracts")
            
            print(f"✓ AbstractForest构建完成，包含 {len(abstract_forest)} 个AbstractTree")
        
        # 在构建完AbstractForest后立即保存缓存（防止后续步骤失败导致丢失）
        if cache_file_path:
            try:
                import pickle
                import os
                cache_dir = os.path.dirname(cache_file_path)
                if cache_dir:
                    os.makedirs(cache_dir, exist_ok=True)
                
                # 先保存一个只有AbstractForest的缓存（entity_to_abstract_map暂时为空）
                # 确保 entities_list 不为空
                temp_entities_count = len(entities_list) if entities_list else 0
                if temp_entities_count == 0:
                    print(f"  ⚠ 警告: 保存临时缓存时 entities_list 为空，这可能导致后续缓存验证失败")
                
                temp_cached_data = {
                    'abstract_forest': abstract_forest,
                    'entity_to_abstract_map': {},  # 暂时为空，匹配完实体后会更新
                    'entity_abstract_address_map': {},  # 暂时为空
                    'table_name': table_name,
                    'abstract_forest_only': True,  # 标记这是只有AbstractForest的缓存
                    'entities_count': temp_entities_count,  # 保存实体数量，用于验证缓存有效性
                    'bridge_index_version': BRIDGE_INDEX_VERSION,
                    'chunks_per_node': chunks_per_node,
                }
                
                with open(cache_file_path, 'wb') as f:
                    pickle.dump(temp_cached_data, f)
                print(f"  ✓ AbstractForest已保存到缓存（防止后续步骤失败）: {cache_file_path} (entities_count={temp_entities_count})")
            except Exception as e:
                print(f"  ⚠ 保存AbstractForest缓存失败: {e}，继续执行...")
    
    # Step 4: 建立Entity到Abstract的映射（无论使用已有还是新建的AbstractForest，都需要执行）
    # 新方法：通过chunks建立映射，而不是通过Abstract内容
    print("正在建立Entity到Abstract的映射（通过chunks）...")
    
    entities_set = set(entities_list)
    # 统一使用小写实体名称作为key，确保存储和查询时一致
    # 清理实体名称：移除首尾引号，统一转换为小写
    def clean_entity_name(entity):
        """清理实体名称：移除引号，转换为小写"""
        entity_clean = entity.strip()
        # 移除首尾的引号（单引号或双引号）
        if (entity_clean.startswith('"') and entity_clean.endswith('"')) or \
        (entity_clean.startswith("'") and entity_clean.endswith("'")):
            entity_clean = entity_clean[1:-1].strip()
        return entity_clean.lower()
    
    if config.contextual_fingerprints:
        from rag_base.semantic_index import build_contextual_entity_mapping
        return build_contextual_entity_mapping(vec_db, table_name, abstract_forest, entities_list, cache_file_path, config)
    entity_to_abstract_map_lower = {}
    entity_lower_map = {}
    for entity in entities_set:
        entity_lower = clean_entity_name(entity)
        entity_to_abstract_map_lower[entity_lower] = []
        entity_lower_map[entity_lower] = entity  # 保留原始实体用于调试

    # Adaptive windows make pair_id = chunk_id // n invalid.  Build the exact
    # bridge from the chunk_ids stored by every leaf abstract instead.
    chunk_id_to_nodes = {}
    leaf_text_parts = {}
    for tree in abstract_forest:
        for node in tree.get_all_nodes().values():
            if getattr(node, "is_internal", False) or node.get_level() != 0:
                continue
            leaf_text_parts[node.get_pair_id()] = []
            for chunk_id in node.get_chunk_ids():
                chunk_id_to_nodes.setdefault(int(chunk_id), []).append(node)
    
    # 从向量数据库流式读取chunks（不一次性加载到内存）
    print("正在从向量数据库读取chunks（流式处理，减少内存占用）...")
    
    # 先统计chunk数量（用于进度条）
    chunk_count = 0
    try:
        all_data = vec_db.extract_data(table_name)
        for vec, metadata in all_data:
            meta_dict = dict(metadata)
            if meta_dict.get("type") == "raw_chunk":
                chunk_count += 1
    except Exception as e:
        print(f"Warning: Failed to count chunks from vector database: {e}")
        chunk_count = 0
    
    print(f"检测到 {chunk_count} 个chunks，开始流式处理...")
    
    # Match configured entities with spaCy's compiled PhraseMatcher.  The old
    # nested loop was O(chunks * entities), which is tens of billions of string
    # checks on the MedQA textbooks.  Phrase matching is linear in corpus text
    # plus actual matches and preserves overlapping configured entities.
    print("正在匹配实体和chunks（PhraseMatcher批处理）...")
    if entity_nlp is None:
        from entity.ruler import enhance_spacy
        entity_nlp = enhance_spacy(list(entity_lower_map), language="en")
    entity_ruler = entity_nlp.get_pipe("entity_ruler")
    phrase_matcher = entity_ruler.phrase_matcher
    token_matcher = entity_ruler.matcher
    entity_node_ids = {entity: set() for entity in entity_to_abstract_map_lower}

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    def flush_entity_batch(records):
        if not records:
            return
        texts = [record[1] for record in records]
        for (_, content, abstract_nodes), doc in zip(
            records,
            entity_nlp.pipe(texts, batch_size=128, disable=["entity_ruler"]),
        ):
            for abstract_node in abstract_nodes:
                leaf_text_parts[abstract_node.get_pair_id()].append(content)
            matched_entities = {
                clean_entity_name(doc[start:end].text)
                for _, start, end in list(phrase_matcher(doc)) + list(token_matcher(doc))
            }
            for entity_lower in matched_entities:
                if entity_lower not in entity_to_abstract_map_lower:
                    continue
                for abstract_node in abstract_nodes:
                    pair_id = abstract_node.get_pair_id()
                    if pair_id not in entity_node_ids[entity_lower]:
                        entity_node_ids[entity_lower].add(pair_id)
                        entity_to_abstract_map_lower[entity_lower].append(abstract_node)

    processed_count = 0
    records = []
    pbar = tqdm(total=chunk_count, desc="匹配实体和chunks", unit="chunk") if tqdm else None
    try:
        for _, metadata in vec_db.extract_data(table_name):
            meta_dict = dict(metadata)
            if meta_dict.get("type") != "raw_chunk":
                continue
            processed_count += 1
            if pbar:
                pbar.update(1)
            chunk_id_value = meta_dict.get("chunk_id")
            chunk_content = meta_dict.get("content", meta_dict.get("title", ""))
            if chunk_id_value in (None, "") or not chunk_content:
                continue
            try:
                chunk_id = int(chunk_id_value)
            except (TypeError, ValueError):
                continue
            abstract_nodes = chunk_id_to_nodes.get(chunk_id, [])
            if not abstract_nodes:
                continue
            records.append((chunk_id, chunk_content, abstract_nodes))
            if len(records) >= 256:
                flush_entity_batch(records)
                records = []
        flush_entity_batch(records)
    except Exception as exc:
        raise RuntimeError("Failed to map entities to raw chunks") from exc
    finally:
        if pbar:
            pbar.close()

    # Weight and prune entity-to-abstract links instead of treating every mention
    # as equally important.  TF-IDF discounts ubiquitous entities, while first
    # position and local frequency retain salient mentions.
    abstract_texts = {
        pair_id: "\n".join(parts)
        for pair_id, parts in leaf_text_parts.items()
        if parts
    }
    entity_scores = compute_entity_abstract_scores(
        abstract_texts,
        entity_to_abstract_map_lower.keys(),
        entity_pair_ids={
            entity: [node.get_pair_id() for node in nodes]
            for entity, nodes in entity_to_abstract_map_lower.items()
        },
    )
    for entity, nodes in list(entity_to_abstract_map_lower.items()):
        scored_nodes = [
            (node, entity_scores.get(entity, {}).get(node.get_pair_id(), 0.0))
            for node in nodes
        ]
        kept = [item for item in scored_nodes if item[1] >= config.entity_score_threshold]
        if not kept and scored_nodes:
            kept = [max(scored_nodes, key=lambda item: item[1])]
        kept.sort(key=lambda item: item[1], reverse=True)
        entity_to_abstract_map_lower[entity] = [node for node, _ in kept]
        for node, score in kept:
            node.add_entity(entity, score=score)

    # Internal summaries that explicitly preserve an entity are also valid
    # Cuckoo entry points.  This makes downward traversal meaningful for detail
    # queries while keeping unsupported entities out of higher levels.
    ancestor_texts = {}
    for entity, leaf_nodes in list(entity_to_abstract_map_lower.items()):
        expanded_nodes = list(leaf_nodes)
        expanded_node_ids = {id(node) for node in leaf_nodes}
        for leaf in leaf_nodes:
            child_score = leaf.get_entity_score(entity, default=0.0)
            ancestor = leaf.get_parent()
            distance = 1
            while ancestor is not None:
                ancestor_id = id(ancestor)
                if ancestor_id not in ancestor_texts:
                    ancestor_texts[ancestor_id] = ancestor.get_content().casefold()
                if entity in ancestor_texts[ancestor_id]:
                    score = child_score * (0.85 ** distance)
                    ancestor.add_entity(entity, score=score)
                    if ancestor_id not in expanded_node_ids:
                        expanded_node_ids.add(ancestor_id)
                        expanded_nodes.append(ancestor)
                ancestor = ancestor.get_parent()
                distance += 1
        expanded_nodes.sort(
            key=lambda node: node.get_entity_score(entity, default=0.0),
            reverse=True,
        )
        entity_to_abstract_map_lower[entity] = expanded_nodes
    
    # 统计信息（使用小写映射）
    entities_with_abstracts = sum(1 for v in entity_to_abstract_map_lower.values() if v)
    print(f"建立了映射：{entities_with_abstracts}/{len(entities_set)} 个entities找到了对应的abstracts")
    
    # Step 5: 更新Cuckoo Filter的地址映射（将EntityNode地址替换为AbstractNode地址）
    # 现在直接在C++层面更新Cuckoo Filter
    # 使用小写实体名称作为key，确保与查询时一致
    print("正在更新Cuckoo Filter地址映射（使用Abstract地址）...")
    try:
        from trag_tree.set_cuckoo_abstract_addresses import update_cuckoo_filter_with_abstract_addresses
        update_cuckoo_filter_with_abstract_addresses(entity_to_abstract_map_lower)  # 使用小写映射
        print("✓ Cuckoo Filter地址映射已更新到C++层")
    except Exception as e:
        print(f"Warning: Failed to update Cuckoo Filter addresses: {e}")
        raise RuntimeError(
            "Bridge-RAG requires the compiled Cuckoo Filter; refusing to bypass "
            "fingerprint lookup with a Python dictionary"
        ) from e
        # 回退到Python层面的映射
        from trag_tree.update_cuckoo_with_abstracts import update_cuckoo_filter_with_abstract_addresses as update_py_mapping
        # 对于forest，需要为每个tree分别更新映射
        entity_abstract_address_map = {}
        for tree in abstract_forest:
            tree_map = update_py_mapping(entity_to_abstract_map_lower, tree)
            # 合并映射（使用小写实体名称）
            for entity, nodes in tree_map.items():
                entity_lower = entity.lower()
                if entity_lower not in entity_abstract_address_map:
                    entity_abstract_address_map[entity_lower] = []
                entity_abstract_address_map[entity_lower].extend(
                    node.get_pair_id() for node in nodes
                )
        return abstract_forest, entity_to_abstract_map_lower, entity_abstract_address_map
    
    # Python层面的映射仍然保留，用于查询（使用小写实体名称）
    entity_abstract_address_map = {
        entity: [node.get_pair_id() for node in nodes]
        for entity, nodes in entity_to_abstract_map_lower.items()
    }
    
    # 如果提供了缓存路径，更新缓存（包含完整的entity映射）
    if cache_file_path:
        try:
            import pickle
            # 确保 entities_list 不为空，如果为空则使用 entity_to_abstract_map_lower 的键数量
            entities_count = len(entities_list) if entities_list else len(entity_to_abstract_map_lower)
            if entities_count == 0:
                print(f"  ⚠ 警告: entities_list 为空，使用 entity_to_abstract_map 的键数量: {len(entity_to_abstract_map_lower)}")
                entities_count = len(entity_to_abstract_map_lower)
            
            # 更新缓存，包含完整的entity映射
            cached_data = {
                'abstract_forest': abstract_forest,
                'entity_to_abstract_map': entity_to_abstract_map_lower,
                'entity_abstract_address_map': entity_abstract_address_map,
                'table_name': table_name,
                'abstract_forest_only': False,  # 标记这是完整缓存
                'entities_count': entities_count,  # 保存实体数量，用于验证缓存有效性
                'bridge_index_version': BRIDGE_INDEX_VERSION,
                'chunks_per_node': chunks_per_node,
            }
            
            with open(cache_file_path, 'wb') as f:
                pickle.dump(cached_data, f)
            print(f"  ✓ 缓存已更新（包含完整的entity映射）: {cache_file_path}")
            print(f"    保存的实体数量: {entities_count}, entity_to_abstract_map大小: {len(entity_to_abstract_map_lower)}")
        except Exception as e:
            print(f"  ⚠ 更新缓存失败: {e}，但不影响运行")
            import traceback
            traceback.print_exc()
    
    return abstract_forest, entity_to_abstract_map_lower, entity_abstract_address_map
