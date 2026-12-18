import os
import signal

# 确保在导入其他模块之前加载.env文件
from dotenv import load_dotenv
load_dotenv()

def forceful_exit(signum, frame):
    print("\n\n!! 检测到 Ctrl+C，正在强制终止程序 (os._exit) ...", flush=True)
    os._exit(1)

signal.signal(signal.SIGINT, forceful_exit)
try:
    signal.signal(signal.SIGTERM, forceful_exit)
except (AttributeError, ValueError):
    pass

from lab_1806_vec_db import VecDB as RagVecDB
from tqdm.autonotebook import tqdm

from rag_base.embed_model import get_embed_model
from rag_base.bridge_enhancements import (
    BRIDGE_INDEX_VERSION,
    BridgeConfig,
    adaptive_chunk_groups,
    extract_priority_terms,
    fixed_chunk_groups,
)

from nltk.tokenize import sent_tokenize
# Tree and Node are not used in this file, remove unused imports
# from trag_tree.tree import Tree
# from trag_tree.node import Node


def split_string_by_headings(text: str, file_path: str = None):
    """
    按标题分割文本，如果没有标题则按段落分割
    优先按#开头的标题分割，如果没有标题则按空行（段落）分割
    
    Args:
        text: 要分割的文本
        file_path: 文件路径（可选），用于判断是否是TriviaQA文件
    """
    lines = text.split("\n")
    current_block: list[str] = []
    chunks: list[str] = []

    def concat_block():
        if len(current_block) > 0:
            chunk_text = "\n".join(current_block).strip()
            if chunk_text:
                chunks.append(chunk_text)
            current_block.clear()

    # 判断是否是TriviaQA文件（通过路径判断）
    is_triviaqa = file_path and ("wikipedia" in file_path.lower() or "triviaqa" in file_path.lower())
    
    # TriviaQA专用标题检测函数
    def is_triviaqa_heading(line: str, next_line: str = None) -> bool:
        """判断是否是TriviaQA格式的标题
        标题特点：开头直接是字母，整体小于五个词，通常后面跟着空行
        """
        stripped = line.strip()
        if not stripped:
            return False
        
        # 检查开头是否是字母
        if not stripped[0].isalpha():
            return False
        
        # 检查词数是否小于等于5
        words = stripped.split()
        if len(words) > 5:
            return False
        
        # 如果下一行是空行，很可能是标题
        if next_line is not None:
            if not next_line.strip():
                return True
        
        # 如果当前行很短（少于50字符），且只包含字母、数字、空格和常见标点，可能是标题
        if len(stripped) < 50 and all(c.isalnum() or c in ' -_' for c in stripped):
            return True
        
        return False

    # 先检查是否有#开头的标题行
    has_headings = any(line.strip().startswith("#") for line in lines[:100])  # 检查前100行
    
    # 如果是TriviaQA文件，检查是否有TriviaQA格式的标题
    has_triviaqa_headings = False
    if is_triviaqa:
        for i in range(min(100, len(lines) - 1)):
            if is_triviaqa_heading(lines[i], lines[i + 1] if i + 1 < len(lines) else None):
                has_triviaqa_headings = True
                break
    
    if has_triviaqa_headings:
        # TriviaQA格式：按标题分割
        min_chunk_size = 100  # 最小chunk大小（字符数）
        max_chunk_size = 10000  # 最大chunk大小，防止单个chunk过大
        for i, line in enumerate(lines):
            next_line = lines[i + 1] if i + 1 < len(lines) else None
            if is_triviaqa_heading(line, next_line):
                # 检查当前累积的block是否达到最小大小
                current_text = "\n".join(current_block).strip()
                if current_text:
                    # 如果达到最小大小，才分割；否则继续累积到下一个chunk
                    if len(current_text) >= min_chunk_size:
                        # 检查是否超过最大大小
                        if len(current_text) >= max_chunk_size:
                            concat_block()
                        else:
                            concat_block()
            current_block.append(line)
            # 如果当前block超过最大大小，强制分割
            current_text = "\n".join(current_block).strip()
            if current_text and len(current_text) >= max_chunk_size:
                concat_block()
        concat_block()
    elif has_headings:
        # 有markdown标题：按标题分割
        for line in lines:
            if line.strip().startswith("#"):
                concat_block()
            current_block.append(line)
        concat_block()
    else:
        # 没有标题：检查是否是aa_lcr数据集（通过路径判断）
        is_aalcr = file_path and ("lcr" in file_path.lower() or any(x in file_path.lower() for x in ["academia", "company", "government", "industry", "legal", "marketing", "survey"]))
        
        if is_aalcr:
            # aa_lcr数据集：按标题行（不超过5个单词的行）分割
            # 如果chunk长度小于min，强制归入后一段
            # 如果大于max，强制分开
            current_chunk: list[str] = []  # 当前累积的chunk内容
            min_chunk_size = 100  # 最小chunk大小（字符数）
            max_chunk_size = 1000  # 最大chunk大小，防止单个chunk过大
            
            def is_heading_line(line: str) -> bool:
                """判断是否是标题行：不超过5个单词"""
                line_stripped = line.strip()
                if not line_stripped:
                    return False
                # 计算单词数（按空格分割）
                words = line_stripped.split()
                return len(words) <= 5
            
            def get_current_chunk_text() -> str:
                """获取当前chunk的文本"""
                return "\n".join(current_chunk).strip()
            
            def finalize_current_chunk():
                """结束当前chunk并添加到chunks列表"""
                chunk_text = get_current_chunk_text()
                if chunk_text:
                    chunks.append(chunk_text)
                    current_chunk.clear()
            
            for line in lines:
                line_stripped = line.strip()
                
                # 跳过空行
                if not line_stripped:
                    if current_chunk:
                        current_chunk.append("")  # 保留空行作为分隔
                    continue
                
                # 判断是否是标题行
                is_heading = is_heading_line(line)
                
                if is_heading:
                    # 遇到标题行，检查当前chunk
                    current_chunk_text = get_current_chunk_text()
                    
                    if current_chunk_text:
                        # 如果当前chunk > max，先强制分割
                        if len(current_chunk_text) > max_chunk_size:
                            # 强制分割：将当前chunk分割成多个部分
                            paragraphs = current_chunk_text.split("\n\n")
                            temp_chunk = []
                            for para in paragraphs:
                                temp_chunk_text = "\n\n".join(temp_chunk)
                                if temp_chunk_text and len(temp_chunk_text) + len(para) + 2 > max_chunk_size:
                                    # 当前累积的chunk加上新段落会超过max，先保存当前chunk
                                    if temp_chunk_text:
                                        chunks.append(temp_chunk_text)
                                    temp_chunk = [para]
                                else:
                                    temp_chunk.append(para)
                            
                            # 保存剩余的chunk
                            if temp_chunk:
                                current_chunk = temp_chunk
                                current_chunk_text = get_current_chunk_text()
                            else:
                                current_chunk.clear()
                                current_chunk_text = ""
                        
                        # 如果当前chunk >= min，结束当前chunk，开始新chunk
                        if current_chunk_text and len(current_chunk_text) >= min_chunk_size:
                            finalize_current_chunk()
                        # 如果当前chunk < min，不结束，继续累积（归入后一段）
                    
                    # 添加标题行到当前chunk（如果chunk < min，标题行会归入当前chunk；如果chunk >= min，标题行会作为新chunk的开始）
                    current_chunk.append(line)
                else:
                    # 不是标题行，添加到当前chunk
                    current_chunk.append(line)
                    
                    # 检查当前chunk是否超过max，如果超过则强制分割
                    current_chunk_text = get_current_chunk_text()
                    if len(current_chunk_text) > max_chunk_size:
                        # 强制分割：保留最后一部分，前面的部分保存
                        paragraphs = current_chunk_text.split("\n\n")
                        saved_chunks = []
                        remaining = []
                        current_length = 0
                        
                        for para in paragraphs:
                            para_length = len(para)
                            if current_length + para_length + 2 > max_chunk_size and remaining:
                                # 保存当前累积的部分
                                saved_chunks.append("\n\n".join(remaining))
                                remaining = [para]
                                current_length = para_length
                            else:
                                remaining.append(para)
                                current_length += para_length + 2
                        
                        # 保存分割出的chunks
                        for saved_chunk in saved_chunks:
                            if saved_chunk:
                                chunks.append(saved_chunk)
                        
                        # 保留剩余部分
                        current_chunk = remaining if remaining else [line]
            
            # 处理最后一个chunk
            current_chunk_text = get_current_chunk_text()
            if current_chunk_text:
                chunks.append(current_chunk_text)
        else:
            # 其他数据集：按段落（空行）分割
            # 每次累积一个段落，直到总长度 >= min_chunk_size 就结束当前chunk
            current_paragraph: list[str] = []
            accumulated_chunk: list[str] = []  # 累积的段落，用于组成一个chunk
            min_chunk_size = 100  # 最小chunk大小（字符数）
            
            for line in lines:
                line_stripped = line.strip()
                if line_stripped:
                    current_paragraph.append(line)
                else:
                    # 遇到空行，结束当前段落
                    if current_paragraph:
                        paragraph_text = "\n".join(current_paragraph).strip()
                        
                        if paragraph_text:  # 段落不为空
                            accumulated_chunk.append(paragraph_text)
                            
                            # 检查累积的chunk是否达到最小大小
                            chunk_text = "\n\n".join(accumulated_chunk)
                            if len(chunk_text) >= min_chunk_size:
                                # 达到最小大小，结束当前chunk
                                chunks.append(chunk_text)
                                accumulated_chunk = []
                        
                        current_paragraph = []
            
            # 处理最后一个段落
            if current_paragraph:
                paragraph_text = "\n".join(current_paragraph).strip()
                if paragraph_text:
                    accumulated_chunk.append(paragraph_text)
            
            # 处理剩余的累积chunk（即使不够min_chunk_size也添加）
            if accumulated_chunk:
                chunk_text = "\n\n".join(accumulated_chunk)
                if chunk_text:
                    chunks.append(chunk_text)
    
    return chunks


def collect_chunks_from_file(file_path: str):
    """从文件收集chunks，支持.txt和.json文件"""
    # 检查文件扩展名
    if file_path.endswith('.json') or file_path.endswith('.jsonl'):
        # 处理JSON文件（如DART数据集）
        import json
        chunks = []
        file_chunks_map = {}  # 记录每个source的chunks（用于DART数据集）
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                # 尝试加载为JSON数组
                try:
                    data = json.load(file)
                    if isinstance(data, list):
                        # 如果是数组，提取每个元素的文本内容
                        for item in data:
                            if isinstance(item, dict):
                                source_key = None  # 用于分组（DART的source字段）
                                chunk_text = None
                                
                                # 检查source字段（可能在顶层或annotations中）
                                # 首先检查顶层source字段（processed JSON格式）
                                if 'source' in item:
                                    source_key = str(item['source']).strip()
                                
                                # 检查annotations字段（DART原始数据格式）
                                if 'annotations' in item and isinstance(item['annotations'], list) and len(item['annotations']) > 0:
                                    ann = item['annotations'][0]
                                    if isinstance(ann, dict):
                                        if 'text' in ann:
                                            chunk_text = str(ann['text']).strip()
                                        # DART原始数据：source字段在annotations中
                                        if 'source' in ann and not source_key:
                                            source_key = str(ann['source']).strip()
                                
                                # 如果没有从annotations获取，检查其他文本字段
                                if not chunk_text:
                                    text_fields = ['answer', 'text', 'target', 'expected_answer']
                                    for field in text_fields:
                                        if field in item:
                                            text = item[field]
                                            if isinstance(text, str) and text.strip():
                                                chunk_text = text.strip()
                                                break
                                
                                if chunk_text:
                                    chunks.append(chunk_text)
                                    # 如果有source，记录到file_chunks_map（用于分组，如DART）
                                    if source_key:
                                        if source_key not in file_chunks_map:
                                            file_chunks_map[source_key] = []
                                        file_chunks_map[source_key].append(chunk_text)
                    else:
                        # 如果是单个对象，尝试提取文本
                        if isinstance(data, dict):
                            for field in ['answer', 'text', 'target', 'expected_answer']:
                                if field in data:
                                    chunks.append(str(data[field]).strip())
                                    break
                except json.JSONDecodeError:
                    # 如果不是标准JSON，尝试按JSONL处理（每行一个JSON对象）
                    file.seek(0)
                    for line in file:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            item = json.loads(line)
                            if isinstance(item, dict):
                                for field in ['answer', 'text', 'target', 'expected_answer']:
                                    if field in item:
                                        chunks.append(str(item[field]).strip())
                                        break
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            print(f"Warning: Failed to process JSON file {file_path}: {e}")
            return []
        
        # 如果没有提取到chunks，返回空列表
        if not chunks:
            print(f"Warning: No text content extracted from {file_path}")
        
        # 如果有file_chunks_map（DART数据集按source分组），存储到模块级变量
        # 注意：TriviaQA不分组，所有chunks作为一个大的AbstractTree
        if file_chunks_map:
            if not hasattr(collect_chunks_from_file, '_file_chunks_map'):
                collect_chunks_from_file._file_chunks_map = {}
            collect_chunks_from_file._file_chunks_map[file_path] = file_chunks_map
        
        return chunks
    else:
        # 处理文本文件
        # 首先检查是否是已保存的chunks文件（包含 # Chunk 标记）
        with open(file_path, "r", encoding="utf-8") as file:
            # 读取前几行检查格式
            first_lines = []
            for _ in range(10):
                line = file.readline()
                if not line:
                    break
                first_lines.append(line)
            file.seek(0)
            
            # 检查是否包含 # Chunk 标记（这是已保存的chunks文件格式）
            is_chunks_file = any(line.strip().startswith("# Chunk") for line in first_lines)
            
            if is_chunks_file:
                # 这是已保存的chunks文件，直接按 # Chunk 标记读取，不要重新分割
                chunks = []
                current_chunk_lines = []
                for line in file:
                    stripped = line.strip()
                    if stripped.startswith("# Chunk"):
                        # 遇到新的chunk标记，保存之前的chunk
                        if current_chunk_lines:
                            chunk_text = "\n".join(current_chunk_lines).strip()
                            if chunk_text:
                                chunks.append(chunk_text)
                            current_chunk_lines = []
                    else:
                        # 累积chunk内容（保留原始格式，包括空行）
                        current_chunk_lines.append(line.rstrip('\n'))
                
                # 处理最后一个chunk
                if current_chunk_lines:
                    chunk_text = "\n".join(current_chunk_lines).strip()
                    if chunk_text:
                        chunks.append(chunk_text)
                
                # 尝试读取metadata JSON文件（用于恢复source_file和subfolder_path）
                metadata_file = file_path.replace('.txt', '_metadata.json')
                if os.path.exists(metadata_file):
                    try:
                        import json
                        with open(metadata_file, 'r', encoding='utf-8') as f:
                            metadata = json.load(f)
                            file_chunks_map = metadata.get('file_chunks_map')
                            if file_chunks_map:
                                # 将file_chunks_map存储到模块级变量，供load_vec_db使用
                                if not hasattr(collect_chunks_from_file, '_file_chunks_map'):
                                    collect_chunks_from_file._file_chunks_map = {}
                                collect_chunks_from_file._file_chunks_map[file_path] = file_chunks_map
                    except Exception as e:
                        print(f"Warning: 无法读取metadata文件 {metadata_file}: {e}")
                
                return chunks
            else:
                # 这是原始文本文件，需要分割
                data = file.read()
                return split_string_by_headings(data, file_path=file_path)


def collect_chunks_from_dir(dir: str):
    chunks: list[str] = []
    file_chunks_map: dict[str, list[str]] = {}  # 记录每个文件的chunks
    # 使用os.walk递归遍历所有子目录，与extract_chunks_from_medqa保持一致
    for root, dirs, files in os.walk(dir):
        for filename in files:
            if filename.endswith(".txt"):
                file_path = os.path.join(root, filename)
                file_chunks = collect_chunks_from_file(file_path)
                chunks.extend(file_chunks)
                # 使用相对路径作为key，保持与source_file一致
                rel_path = os.path.relpath(file_path, dir)
                file_chunks_map[rel_path] = file_chunks
                
                # 提取子文件夹路径（相对于根目录的子文件夹）
                # 例如：如果dir是 D:\...\lcr，文件是 D:\...\lcr\Academia\file.txt
                # 那么subfolder_path应该是 Academia
                subfolder_path = os.path.relpath(root, dir)
                # 如果subfolder_path是当前目录（.），说明文件在根目录，使用根目录名
                if subfolder_path == '.':
                    # 使用根目录的basename作为子文件夹名
                    subfolder_path = os.path.basename(os.path.abspath(dir))
                # 将子文件夹路径也保存到file_chunks_map中（使用特殊key格式）
                # 这样在metadata中可以保存子文件夹路径而不是文件路径
                subfolder_key = f"__subfolder__{subfolder_path}"
                if subfolder_key not in file_chunks_map:
                    file_chunks_map[subfolder_key] = []
                file_chunks_map[subfolder_key].extend(file_chunks)
    # 将文件映射信息存储到模块级变量，供后续使用
    if not hasattr(collect_chunks_from_dir, '_file_chunks_map'):
        collect_chunks_from_dir._file_chunks_map = {}
    collect_chunks_from_dir._file_chunks_map[dir] = file_chunks_map
    return chunks


def collect_chunks(dir_or_file: str):
    if os.path.isdir(dir_or_file):
        return collect_chunks_from_dir(dir_or_file)
    chunks = collect_chunks_from_file(dir_or_file)
    # 对于JSON文件，如果有file_chunks_map，也需要传递
    return chunks


def generate_abstract_with_llm_concurrent(chunk1: str, chunk2: str = None, model_name: str = "gpt-3.5-turbo") -> str:
    """
    并发版本的单个abstract生成（用于线程池）
    
    Args:
        chunk1: 第一个chunk的文本
        chunk2: 第二个chunk的文本（可选）
        model_name: LLM模型名称
        
    Returns:
        生成的摘要文本
    """
    return generate_abstract_with_llm(chunk1, chunk2, model_name)


def generate_abstracts_batch_concurrent(chunk_groups: list[tuple[str, ...]], model_name: str = "gpt-3.5-turbo", max_workers: int = 10, retry_times: int = 2, write_callback=None, chunk_pairs_for_callback=None, chunks_per_node: int = 5, entity_priorities_list=None) -> list[str]:
    """
    并发批量生成abstracts，使用线程池并行处理多个chunk groups（带重试机制）
    
    Args:
        chunk_groups: [(chunk1, chunk2, ...), ...] 列表，每个group包含chunks_per_node个chunks
        model_name: LLM模型名称
        max_workers: 最大并发线程数（默认10，会根据数据集大小自动调整）
        retry_times: 失败重试次数（默认2次）
        write_callback: 可选的回调函数，每完成一个abstract时调用 write_callback(idx, abstract_text, chunk_groups_ref)
        chunk_pairs_for_callback: 传递给write_callback的chunk_groups引用，用于访问原文（保持参数名向后兼容）
        chunks_per_node: 固定窗口兼容模式的group大小（论文默认5）
        
    Returns:
        生成的abstract列表
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import time
    
    if not chunk_groups:
        return []
    if entity_priorities_list is not None and len(entity_priorities_list) != len(chunk_groups):
        raise ValueError("Entity importance must precede every group's summary")
    
    print(f"  使用并发模式生成 {len(chunk_groups)} 个abstracts（最大并发数: {max_workers}，重试次数: {retry_times}）...", flush=True)
    
    results = [None] * len(chunk_groups)
    completed_count = 0
    failed_count = 0
    start_time = time.time()
    strict_llm = os.getenv("BRIDGE_STRICT_LLM", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }
    
    def generate_with_retry(group_chunks: tuple[str, ...], idx: int) -> tuple[int, str]:
        """带重试的abstract生成"""
        last_error = None
        for attempt in range(retry_times + 1):
            try:
                abstract_text = generate_abstract_with_llm(list(group_chunks), model_name=model_name,
                    entity_priorities=entity_priorities_list[idx] if entity_priorities_list is not None else None)
                return (idx, abstract_text)
            except Exception as e:
                last_error = e
                if attempt < retry_times:
                    # 等待后重试（指数退避）
                    wait_time = (attempt + 1) * 0.5
                    time.sleep(wait_time)
                else:
                    if strict_llm:
                        raise RuntimeError(
                            f"abstract {idx} generation failed after {retry_times} retries"
                        ) from last_error
                    # 最后一次尝试失败，返回fallback
                    print(f"  ⚠ abstract {idx} 生成失败（已重试{retry_times}次）: {e}，使用简单合并作为fallback", flush=True)
                    fallback_text = "\n".join(group_chunks)
                    return (idx, fallback_text)
        # 理论上不会到这里，但为了安全
        fallback_text = "\n".join(group_chunks)
        return (idx, fallback_text)
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_idx = {
            executor.submit(generate_with_retry, group_chunks, idx): idx
            for idx, group_chunks in enumerate(chunk_groups)
        }
        
        # 使用tqdm显示进度
        with tqdm(total=len(chunk_groups), desc="生成abstracts", unit="个") as pbar:
            # 收集结果
            for future in as_completed(future_to_idx):
                try:
                    idx, abstract_text = future.result()
                    results[idx] = abstract_text
                    completed_count += 1
                    pbar.update(1)
                    
                    # 如果提供了写入回调，实时写入
                    if write_callback:
                        # 传递chunk_groups以便回调函数可以访问原文
                        if chunk_pairs_for_callback:
                            write_callback(idx, abstract_text, chunk_pairs_for_callback)
                        else:
                            write_callback(idx, abstract_text)
                    
                except Exception as e:
                    idx = future_to_idx[future]
                    failed_count += 1
                    if strict_llm:
                        for pending in future_to_idx:
                            pending.cancel()
                        raise RuntimeError(
                            f"Strict LLM mode aborted at abstract {idx}"
                        ) from e
                    print(f"  ⚠ abstract {idx} 生成异常: {e}，使用简单合并作为fallback", flush=True)
                    # 使用简单合并作为fallback
                    group_chunks = chunk_groups[idx]
                    fallback_text = "\n".join(group_chunks)
                    results[idx] = fallback_text
                    pbar.update(1)
                    
                    # 如果提供了写入回调，实时写入fallback结果
                    if write_callback:
                        if chunk_pairs_for_callback:
                            write_callback(idx, fallback_text, chunk_pairs_for_callback)
                        else:
                            write_callback(idx, fallback_text)
    
    # 确保所有结果都有值
    for idx, result in enumerate(results):
        if result is None:
            if strict_llm:
                raise RuntimeError(f"Strict LLM mode produced no result for abstract {idx}")
            group_chunks = chunk_groups[idx]
            results[idx] = "\n".join(group_chunks)
    
    elapsed = time.time() - start_time
    success_count = len(chunk_groups) - failed_count
    success_rate = (success_count / len(chunk_groups) * 100) if len(chunk_groups) > 0 else 0
    avg_speed = len(chunk_groups) / elapsed if elapsed > 0 else 0
    print(f"  ✓ 并发生成完成，总耗时: {elapsed:.2f}秒，平均速度: {avg_speed:.2f} 个/秒，成功率: {success_rate:.1f}%", flush=True)
    
    return results


def generate_abstracts_batch(chunk_groups: list[tuple[str, ...]], model_name: str = "gpt-3.5-turbo", chunks_per_node: int = 5) -> list[str]:
    """
    批量生成abstracts，一次性处理多个chunk groups（保留原实现作为fallback）
    
    Args:
        chunk_groups: [(chunk1, chunk2, ...), ...] 列表，每个group包含chunks_per_node个chunks
        model_name: LLM模型名称
        chunks_per_node: 固定窗口兼容模式的group大小（论文默认5）
        
    Returns:
        生成的abstract列表
    """
    try:
        from openai import OpenAI
        import os
        import httpx
        
        # 获取API配置
        api_key = os.environ.get("ARK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        base_url = os.environ.get("BASE_URL") or "https://ark.cn-beijing.volces.com/api/v3"
        actual_model_name = os.environ.get("MODEL_NAME", model_name)
        
        if not api_key:
            raise RuntimeError("未设置API key（ARK_API_KEY或OPENAI_API_KEY），无法使用LLM生成abstract。")
        
        # 使用httpx.Timeout设置超时配置
        timeout_config = httpx.Timeout(60.0, connect=20.0)  # 总超时60秒，连接超时20秒
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_config)
        
        # 构建批量输入的prompt（使用英文，确保摘要语言与原文一致）
        batch_inputs = []
        for i, group_chunks in enumerate(chunk_groups):
            input_text = "\n".join(group_chunks)
            priority_terms = extract_priority_terms(group_chunks)
            priority_text = ", ".join(priority_terms) if priority_terms else "None"
            batch_inputs.append(
                f"Text group {i+1}:\nPriority entities/terms: {priority_text}\n{input_text}\n"
            )
        
        batch_text = "\n---\n".join(batch_inputs)
        
        prompt = f"""Please generate concise summaries for the following text groups, retaining key information. Groups are separated by "---" and may contain different numbers of consecutive chunks.

The priority entities/terms are index anchors. Preserve their important attributes and relationships whenever they are supported by the source. Do not invent facts merely to mention a term.

{batch_text}

Please generate one summary for each text group, separated by "---Summary---". Output only the summary content, without numbering."""
        
        # 调用LLM API
        is_ark_api = "ark.cn-beijing.volces.com" in base_url
        if is_ark_api:
            try:
                response = client.responses.create(
                    model=actual_model_name,
                    input=[{
                        "role": "user",
                        "content": [{"type": "input_text", "text": prompt}]
                    }]
                )
                summary_text = ""
                if response.output:
                    for item in response.output:
                        if hasattr(item, 'type') and item.type == 'message' and hasattr(item, 'content'):
                            if item.content and len(item.content) > 0:
                                if hasattr(item.content[0], 'text'):
                                    summary_text = item.content[0].text
                                    break
                    if not summary_text and hasattr(response, 'output_text'):
                        summary_text = response.output_text
            except Exception as ark_error:
                try:
                    response = client.chat.completions.create(
                        model=actual_model_name,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    summary_text = response.choices[0].message.content
                except Exception as openai_error:
                    raise RuntimeError(f"ARK API和OpenAI API都失败。ARK错误: {ark_error}，OpenAI错误: {openai_error}")
        else:
            try:
                response = client.chat.completions.create(
                    model=actual_model_name,
                    messages=[{"role": "user", "content": prompt}]
                )
                summary_text = response.choices[0].message.content
            except Exception as openai_error:
                raise RuntimeError(f"OpenAI API调用失败。错误: {openai_error}")
        
        # 解析批量返回的摘要
        summaries = summary_text.split("---Summary---")
        # 清理每个摘要
        summaries = [s.strip() for s in summaries if s.strip()]
        
        # 如果解析的摘要数量不对，尝试其他分隔符
        if len(summaries) != len(chunk_groups):
            summaries = summary_text.split("---")
            summaries = [s.strip() for s in summaries if s.strip() and "文本对" not in s]
        
        # 如果还是不对，尝试按段落分割
        if len(summaries) != len(chunk_groups):
            summaries = [s.strip() for s in summary_text.split("\n\n") if s.strip() and len(s.strip()) > 10]
        
        # 如果仍然不对，尝试其他方法
        if len(summaries) != len(chunk_groups):
            # 按行分割，合并空行之间的内容
            lines = summary_text.split("\n")
            summaries = []
            current_summary = []
            for line in lines:
                line = line.strip()
                if line:
                    current_summary.append(line)
                elif current_summary:
                    summaries.append("\n".join(current_summary))
                    current_summary = []
            if current_summary:
                summaries.append("\n".join(current_summary))
        
        # 如果解析失败，至少返回一些摘要（可能是合并的）
        if len(summaries) != len(chunk_groups):
            print(f"  ⚠ 警告：批量摘要解析数量不匹配（期望{len(chunk_groups)}，得到{len(summaries)}），尝试调整...")
            # 如果摘要太少，可能需要回退到单独生成
            # 但如果摘要太多或太少，至少返回解析到的部分
            if len(summaries) > len(chunk_groups):
                summaries = summaries[:len(chunk_groups)]
            elif len(summaries) < len(chunk_groups):
                # 重复最后一个摘要或使用简单合并
                last_summary = summaries[-1] if summaries else ""
                while len(summaries) < len(chunk_groups):
                    summaries.append(last_summary)
        
        return summaries
        
    except Exception as e:
        raise RuntimeError(f"批量LLM摘要生成失败。错误: {e}")


def _generate_abstract_with_llm_uncached(chunks: list[str] | str, chunk2: str = None, model_name: str = "gpt-3.5-turbo", summary_kind: str = "leaf", entity_priorities=None) -> str:
    """
    调用LLM API生成摘要
    
    Args:
        chunks: chunk文本列表，或者单个chunk文本（向后兼容）
        chunk2: 第二个chunk的文本（可选，向后兼容，如果chunks是字符串则使用）
        model_name: LLM模型名称
        
    Returns:
        生成的摘要文本
    """
    # 向后兼容：如果chunks是字符串，则转换为列表
    if isinstance(chunks, str):
        chunk_list = [chunks]
        if chunk2:
            chunk_list.append(chunk2)
    else:
        chunk_list = chunks
    try:
        from openai import OpenAI
        import os
        import httpx
        
        # 获取API配置
        api_key = os.environ.get("ARK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        base_url = os.environ.get("BASE_URL") or "https://ark.cn-beijing.volces.com/api/v3"
        # 使用环境变量中的模型名，如果没有则使用参数传入的model_name
        actual_model_name = os.environ.get("MODEL_NAME", model_name)
        
        if not api_key:
            raise RuntimeError("未设置API key（ARK_API_KEY或OPENAI_API_KEY），无法使用LLM生成abstract。请设置API key后再试。")
        
        # 使用httpx.Timeout设置超时配置
        timeout_config = httpx.Timeout(60.0, connect=20.0)  # 总超时60秒，连接超时20秒
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_config, max_retries=0)
        
        # 构建输入文本
        input_text = "\n".join(chunk_list)
        
        if entity_priorities is None:
            priority_terms = extract_priority_terms(chunk_list)
            priority_text = ", ".join(priority_terms) if priority_terms else "None"
        else:
            priority_text = ", ".join(f"{entity} [importance={float(score):.4f}]" for entity, score in entity_priorities.items()) or "None"

        # Priority terms keep the entity-to-abstract bridge intact without forcing hallucinations.
        prompt = f"""Please generate a concise summary of the following text, retaining key information.
Preserve the important attributes and relationships of the listed priority entities/terms when supported by the text. Do not invent missing facts.

Priority entities/terms: {priority_text}

{input_text}

Summary:"""
        if summary_kind == "internal":
            prompt = (
                "Combine the child summaries into ONE higher-level abstract of at most 180 words. "
                "Keep the central facts and important entity relationships. Do not reproduce tables, "
                "lists of every number, child-by-child descriptions, or reasoning. Output only the abstract.\n\n"
                + prompt
            )
        
        # 调用LLM API
        is_ark_api = "ark.cn-beijing.volces.com" in base_url
        if is_ark_api:
            # ARK API格式
            try:
                response = client.responses.create(
                    model=actual_model_name,
                    input=[{
                        "role": "user",
                        "content": [{"type": "input_text", "text": prompt}]
                    }]
                )
                # ARK API响应格式：response.output是列表，需要找到type='message'的项
                summary = ""
                if response.output:
                    for item in response.output:
                        if hasattr(item, 'type') and item.type == 'message' and hasattr(item, 'content'):
                            if item.content and len(item.content) > 0:
                                if hasattr(item.content[0], 'text'):
                                    summary = item.content[0].text
                                    break
                    if not summary and hasattr(response, 'output_text'):
                        summary = response.output_text
            except Exception as ark_error:
                # 回退到标准OpenAI格式
                try:
                    response = client.chat.completions.create(
                        model=actual_model_name,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    summary = response.choices[0].message.content
                except Exception as openai_error:
                    raise RuntimeError(f"ARK API和OpenAI API都失败，无法生成abstract。ARK错误: {ark_error}，OpenAI错误: {openai_error}")
        else:
            # 标准OpenAI格式
            try:
                from rag_base.api_budget import summary_request
                response = summary_request(lambda: client.chat.completions.create(
                    model=actual_model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=int(os.getenv("BRIDGE_INTERNAL_MAX_TOKENS", "8192") if summary_kind == "internal" else os.getenv("BRIDGE_SUMMARY_MAX_TOKENS", "4096")),
                    **({"extra_body": {"thinking": {"type": "disabled"}}}
                       if "deepseek" in actual_model_name.casefold() else {}),
                ))
                if response.choices[0].finish_reason == "length":
                    details = getattr(response.usage, "completion_tokens_details", None)
                    reasoning = getattr(details, "reasoning_tokens", None)
                    raise RuntimeError(
                        f"Summary exceeded token limit (kind={summary_kind}, "
                        f"content_chars={len(response.choices[0].message.content or '')}, reasoning_tokens={reasoning})"
                    )
                summary = response.choices[0].message.content
            except Exception as openai_error:
                raise RuntimeError(f"OpenAI API调用失败，无法生成abstract。错误: {openai_error}")
        
        if not summary or not summary.strip():
            raise RuntimeError("Model returned an empty summary")
        return summary.strip()
        
    except Exception as e:
        # 如果LLM调用失败，抛出错误，不允许回退到简单合并
        raise RuntimeError(f"LLM摘要生成失败，不允许使用简单合并。错误: {e}")


def generate_abstract_with_llm(chunks, chunk2=None, model_name="gpt-3.5-turbo", summary_kind="leaf", entity_priorities=None):
    """Persist each successful model summary so a long index build can resume."""
    cache_root = os.getenv("BRIDGE_SUMMARY_CACHE_DIR")
    if not cache_root:
        return _generate_abstract_with_llm_uncached(chunks, chunk2, model_name, summary_kind, entity_priorities)
    import hashlib
    import json
    import threading
    from pathlib import Path

    chunk_list = ([chunks] + ([chunk2] if chunk2 else [])) if isinstance(chunks, str) else list(chunks)
    identity = {
        "version": BRIDGE_INDEX_VERSION,
        "model": os.getenv("MODEL_NAME", model_name),
        "endpoint": os.getenv("BASE_URL", ""),
        "summary_thinking": "disabled" if "deepseek" in os.getenv("MODEL_NAME", model_name).casefold() else "default",
        "max_tokens": os.getenv("BRIDGE_SUMMARY_MAX_TOKENS", "4096"),
        "chunks": chunk_list,
        "entity_priorities": entity_priorities,
    }
    if summary_kind == "internal":
        identity["internal_summary_policy"] = "entity-weighted-180-v2" if entity_priorities is not None else "bounded-180-v1"
        identity["max_tokens"] = os.getenv("BRIDGE_INTERNAL_MAX_TOKENS", "8192")
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    directory = Path(cache_root)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest}.json"
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("summary"):
            return cached["summary"]
    summary = _generate_abstract_with_llm_uncached(chunk_list, model_name=model_name, summary_kind=summary_kind, entity_priorities=entity_priorities)
    temporary = path.with_suffix(f".{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps({"summary": summary, "model": identity["model"]}, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
    return summary


def _build_abstract_group_specs(
    chunks: list[str],
    chunk_id_to_file: dict[int, str],
    *,
    chunks_per_node: int,
    adaptive_window: bool,
    min_window: int,
    max_window: int,
    similarity_threshold: float,
) -> list[list[int]]:
    """Build consecutive groups without ever crossing a source-file boundary."""

    if not chunks:
        return []
    segments: list[list[int]] = []
    current: list[int] = []
    previous_source = object()
    for chunk_id in range(len(chunks)):
        source = chunk_id_to_file.get(chunk_id, "__default__")
        if current and source != previous_source:
            segments.append(current)
            current = []
        current.append(chunk_id)
        previous_source = source
    if current:
        segments.append(current)

    embeddings = None
    if adaptive_window:
        model = get_embed_model()
        embeddings = model.encode(chunks, normalize_embeddings=True, show_progress_bar=True)

    group_specs: list[list[int]] = []
    for segment in segments:
        if adaptive_window:
            local_embeddings = [embeddings[index] for index in segment]
            local_groups = adaptive_chunk_groups(
                local_embeddings,
                min_window=min_window,
                max_window=max_window,
                similarity_threshold=similarity_threshold,
            )
        else:
            local_groups = fixed_chunk_groups(len(segment), chunks_per_node)
        group_specs.extend([[segment[index] for index in group] for group in local_groups])
    return group_specs


def expand_chunks_to_tree_nodes(
    chunks: list[str],
    use_llm_summary: bool = True,
    model_name: str = "gpt-3.5-turbo",
    file_chunks_map: dict[str, list[str]] = None,
    chunks_per_node: int = 5,
    root_dir: str = None,
    adaptive_window: bool | None = None,
    min_window: int | None = None,
    max_window: int | None = None,
    similarity_threshold: float | None = None,
):
    """
    Build a mixed knowledge base:
    - Keep every raw chunk as a raw knowledge node
    - Paper mode: every 5 consecutive chunks share one summary node
    - Improved mode: a bounded semantic window chooses 2-8 consecutive chunks
    - Summary is generated by LLM API (if use_llm_summary=True)

    This forms a coarser hierarchical structure suitable for document-level abstraction.
    
    Args:
        chunks: 原始chunks列表
        use_llm_summary: 是否使用LLM生成摘要（默认True）
        model_name: LLM模型名称（默认gpt-3.5-turbo）
        file_chunks_map: 分组键到chunks的映射
            - 对于目录（MedQA）: {filename: [chunks]}
        chunks_per_node: 固定窗口兼容模式的大小（论文默认5）
            - 对于JSON文件按source分组（DART）: {source: [chunks]}
    """
    config = BridgeConfig.from_env()
    config.validate()
    if os.getenv("BRIDGE_CHUNKS_PER_ABSTRACT") is not None:
        chunks_per_node = config.chunks_per_abstract
    adaptive_window = config.adaptive_window if adaptive_window is None else adaptive_window
    min_window = config.min_window if min_window is None else min_window
    max_window = config.max_window if max_window is None else max_window
    similarity_threshold = (
        config.window_similarity_threshold
        if similarity_threshold is None
        else similarity_threshold
    )
    items = []
    
    # 构建chunk_id到分组键的映射
    # file_chunks_map可能是：
    # 1. {filename: [chunks]} - 对于目录（MedQA）
    # 2. {source: [chunks]} - 对于JSON文件按source分组（DART）
    chunk_id_to_file = {}
    chunk_id_to_subfolder = {}  # 存储chunk_id到子文件夹路径的映射
    if file_chunks_map:
        chunk_id = 0
        # 处理普通文件key，建立chunk_id到文件的映射，并从文件路径中提取子文件夹路径
        for group_key, group_chunks in file_chunks_map.items():
            # 跳过特殊key（如__subfolder__开头的）
            if group_key.startswith("__subfolder__"):
                continue
            for _ in group_chunks:
                chunk_id_to_file[chunk_id] = group_key
                # 从文件路径中提取子文件夹路径
                # 如果group_key是相对路径（如 "Academia\file.txt"），提取子文件夹部分
                if os.sep in group_key or (os.altsep and os.altsep in group_key):
                    # 提取子文件夹路径（去掉文件名）
                    subfolder_rel = os.path.dirname(group_key)
                    if subfolder_rel:
                        # 如果有root_dir，构建完整的子文件夹绝对路径
                        if root_dir:
                            subfolder_abs = os.path.join(root_dir, subfolder_rel)
                            subfolder_abs = os.path.normpath(subfolder_abs)  # 规范化路径
                            chunk_id_to_subfolder[chunk_id] = subfolder_abs
                        else:
                            chunk_id_to_subfolder[chunk_id] = subfolder_rel
                    else:
                        # 如果文件在根目录，使用root_dir作为子文件夹路径
                        if root_dir:
                            chunk_id_to_subfolder[chunk_id] = os.path.normpath(root_dir)
                else:
                    # 如果group_key不包含路径分隔符，说明文件在根目录
                    if root_dir:
                        chunk_id_to_subfolder[chunk_id] = os.path.normpath(root_dir)
                chunk_id += 1

    # 1) always keep raw chunks
    for idx, chunk in enumerate(chunks):
        meta = {
            "type": "raw_chunk",
            "chunk_id": idx,
            "bridge_index_version": BRIDGE_INDEX_VERSION,
        }
        # 如果知道文件来源，添加到metadata
        if idx in chunk_id_to_file:
            meta["source_file"] = chunk_id_to_file[idx]
        # 如果知道子文件夹路径，添加到metadata（优先使用子文件夹路径）
        if idx in chunk_id_to_subfolder:
            meta["subfolder_path"] = chunk_id_to_subfolder[idx]
        items.append({
            "text": chunk,
            "meta": meta
        })

    # 2) Build leaf abstracts. Fixed mode exactly reproduces the paper's n=5
    # grouping; adaptive mode is the proposed variable semantic window.
    group_specs = _build_abstract_group_specs(
        chunks,
        chunk_id_to_file,
        chunks_per_node=chunks_per_node,
        adaptive_window=adaptive_window,
        min_window=min_window,
        max_window=max_window,
        similarity_threshold=similarity_threshold,
    )
    pair_id = 0
    total_pairs = len(group_specs)
    grouping_name = "adaptive" if adaptive_window else f"fixed-{chunks_per_node}"
    print(
        f"开始生成abstracts（共 {total_pairs} 个，分组策略: {grouping_name}）...",
        flush=True,
    )
    if use_llm_summary and os.getenv("BRIDGE_STRICT_LLM", "0") == "1":
        groups = [tuple(chunks[index] for index in ids) for ids in group_specs]
        summaries = generate_abstracts_batch_concurrent(
            groups,
            model_name=model_name,
            max_workers=int(os.getenv("BRIDGE_INDEX_WORKERS", "8")),
            retry_times=3,
        )
        for pair_id, (ids, summary) in enumerate(zip(group_specs, summaries)):
            if not summary or not summary.strip():
                raise RuntimeError(f"Empty strict summary for pair {pair_id}")
            meta = {
                "type": "tree_node", "pair_id": pair_id,
                "chunk_ids": ids, "covered_chunks": ids,
                "group_size": len(ids), "bridge_index_version": BRIDGE_INDEX_VERSION,
            }
            if ids[0] in chunk_id_to_file:
                meta["source_file"] = chunk_id_to_file[ids[0]]
            if ids[0] in chunk_id_to_subfolder:
                meta["subfolder_path"] = chunk_id_to_subfolder[ids[0]]
            items.append({"text": summary, "meta": meta})
        return items
    
    # 批量生成abstracts（每批处理多个pairs）
    batch_size = 10  # 每批处理10个abstracts（可根据token限制调整）
    
    if use_llm_summary:
        # 批量生成模式
        print(f"使用批量生成模式（每批 {batch_size} 个abstracts）...")
        
        # 先收集所有chunk groups
        chunk_groups = []
        pair_metadata = []  # 存储每个group的元数据
        
        for related_chunk_ids in group_specs:
            group_chunks = [chunks[index] for index in related_chunk_ids]
            first_chunk_id = related_chunk_ids[0]
            
            chunk_groups.append(tuple(group_chunks))
            # 获取第一个chunk的子文件夹路径（如果存在）
            subfolder_path = None
            if related_chunk_ids and related_chunk_ids[0] in chunk_id_to_subfolder:
                subfolder_path = chunk_id_to_subfolder[related_chunk_ids[0]]
            pair_metadata.append({
                "pair_id": len(chunk_groups) - 1,
                "chunk_ids": related_chunk_ids,
                "file_source": chunk_id_to_file.get(first_chunk_id),
                "subfolder_path": subfolder_path  # 保存子文件夹路径
            })
        
        # 分批处理
        # 使用并发模式生成abstracts（更快）
        use_concurrent = True  # 是否使用并发模式
        
        # 根据数据集大小动态调整并发参数
        max_workers = 30

        batch_size_concurrent = 300
        
        print(f"  并发配置: max_workers={max_workers}, batch_size={batch_size_concurrent}", flush=True)
        
        if use_concurrent and len(chunk_groups) > 5:
            # 使用并发模式：将chunk_groups分成多个批次，每批并发处理
            all_abstracts = []
            
            # 创建输出文件用于实时写入
            import json
            import datetime
            # 确保输出目录存在
            output_dir = "./entity_data"
            os.makedirs(output_dir, exist_ok=True)
            output_file = os.path.join(output_dir, f"abstracts_output_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl")
            print(f"  实时写入文件: {output_file}", flush=True)
            
            # 计算总批次数
            total_batches = (len(chunk_groups) + batch_size_concurrent - 1) // batch_size_concurrent
            
            # 打开文件用于实时写入（在整个批次循环期间保持打开）
            output_f = open(output_file, 'a', encoding='utf-8')
            
            try:
                # 使用tqdm显示批次进度
                with tqdm(total=total_batches, desc="批次进度", unit="batch") as batch_pbar:
                    for batch_start in range(0, len(chunk_groups), batch_size_concurrent):
                        batch_end = min(batch_start + batch_size_concurrent, len(chunk_groups))
                        batch_groups = chunk_groups[batch_start:batch_end]
                        batch_meta = pair_metadata[batch_start:batch_end]
                        
                        batch_pbar.set_description(f"批次 {batch_start // batch_size_concurrent + 1}/{total_batches} (abstracts {batch_start + 1}-{batch_end})")
                        
                        try:
                            # 并发生成abstracts（带重试机制，内部有tqdm显示进度）
                            batch_abstracts = generate_abstracts_batch_concurrent(
                                batch_groups, 
                                model_name, 
                                max_workers=max_workers,
                                retry_times=2,  # 失败重试2次
                                chunks_per_node=chunks_per_node
                            )
                        except Exception as e:
                            print(f"  ⚠ 并发生成失败，回退到批量模式: {e}", flush=True)
                            # 回退到批量模式
                            try:
                                batch_abstracts = generate_abstracts_batch(batch_groups, model_name, chunks_per_node=chunks_per_node)
                            except Exception as e2:
                                print(f"  ⚠ 批量生成也失败，使用简单合并: {e2}", flush=True)
                                batch_abstracts = []
                                for group_chunks in batch_groups:
                                    fallback_text = "\n".join(group_chunks)
                                    batch_abstracts.append(fallback_text)
                        
                        # Batch结束后统一写入文件
                        for idx, abstract_text in enumerate(batch_abstracts):
                            meta_info = batch_meta[idx]
                            group_chunks = batch_groups[idx]
                            
                            # 保存原文为列表（长度为chunks_per_node）
                            original_text = list(group_chunks)
                            
                            if not abstract_text or len(abstract_text.strip()) == 0:
                                abstract_text = "\n".join(group_chunks)
                            
                            meta = {
                                "type": "tree_node",
                                "pair_id": meta_info["pair_id"],
                                "chunk_ids": meta_info["chunk_ids"],
                                "covered_chunks": meta_info["chunk_ids"],
                                "group_size": len(meta_info["chunk_ids"]),
                                "bridge_index_version": BRIDGE_INDEX_VERSION,
                            }
                            if meta_info["file_source"]:
                                meta["source_file"] = meta_info["file_source"]
                            # 保存子文件夹路径（优先使用，用于后续查询）
                            if meta_info.get("subfolder_path"):
                                meta["subfolder_path"] = meta_info["subfolder_path"]
                            
                            item = {
                                "text": abstract_text,
                                "original_text": original_text,  # 原文字段为列表
                                "meta": meta
                            }
                            
                            # 写入文件（JSONL格式）
                            output_f.write(json.dumps(item, ensure_ascii=False) + '\n')
                            
                            items.append({
                                "text": abstract_text,
                                "meta": meta
                            })
                        
                        output_f.flush()  # Batch结束后刷新一次
                        all_abstracts.extend(batch_abstracts)
                        batch_pbar.update(1)
            finally:
                output_f.close()
            
            print(f"  ✓ 所有abstracts已写入文件: {output_file}", flush=True)
        else:
            # 使用原来的批量模式（小数据集或禁用并发时）
            for batch_start in range(0, len(chunk_groups), batch_size):
                batch_end = min(batch_start + batch_size, len(chunk_groups))
                batch_groups = chunk_groups[batch_start:batch_end]
                batch_meta = pair_metadata[batch_start:batch_end]
                
                print(f"  正在生成abstract {batch_start + 1}-{batch_end}/{total_pairs}...", flush=True)
                
                try:
                    # 批量生成abstracts
                    batch_abstracts = generate_abstracts_batch(batch_groups, model_name, chunks_per_node=chunks_per_node)
                    
                    # 验证返回的abstracts数量
                    if len(batch_abstracts) != len(batch_groups):
                        print(f"  ⚠ 警告：批量返回的abstracts数量不匹配（期望{len(batch_groups)}，得到{len(batch_abstracts)}）")
                        # 如果数量不匹配，尝试调整
                        if len(batch_abstracts) < len(batch_groups):
                            # 如果返回的太少，使用简单合并作为fallback
                            print(f"  ⚠ 返回的abstracts太少，对缺失的groups使用简单合并")
                            while len(batch_abstracts) < len(batch_groups):
                                idx = len(batch_abstracts)
                                group_chunks = batch_groups[idx]
                                fallback_text = "\n".join(group_chunks)
                                batch_abstracts.append(fallback_text)
                        elif len(batch_abstracts) > len(batch_groups):
                            # 如果返回的太多，只取前面的
                            batch_abstracts = batch_abstracts[:len(batch_groups)]
                    
                    # 处理返回的abstracts
                    for idx, (abstract_text, meta_info) in enumerate(zip(batch_abstracts, batch_meta)):
                        if not abstract_text or len(abstract_text.strip()) == 0:
                            # 如果摘要为空，使用简单合并作为fallback
                            group_chunks = batch_groups[idx]
                            abstract_text = "\n".join(group_chunks)
                        
                        meta = {
                            "type": "tree_node",
                            "pair_id": meta_info["pair_id"],
                            "chunk_ids": meta_info["chunk_ids"],
                            "covered_chunks": meta_info["chunk_ids"],
                            "group_size": len(meta_info["chunk_ids"]),
                            "bridge_index_version": BRIDGE_INDEX_VERSION,
                        }
                        if meta_info["file_source"]:
                            meta["source_file"] = meta_info["file_source"]
                        # 保存子文件夹路径（优先使用，用于后续查询）
                        if meta_info.get("subfolder_path"):
                            meta["subfolder_path"] = meta_info["subfolder_path"]
                        
                        items.append({
                            "text": abstract_text,
                            "meta": meta
                        })
                    
                    # 显示进度
                    if (batch_end) % 50 == 0 or batch_end == total_pairs:
                        print(f"  ✓ 已完成 {batch_end}/{total_pairs} 个abstracts", flush=True)
                
                except Exception as e:
                    print(f"  ✗ 批量生成abstract {batch_start}-{batch_end} 失败: {e}")
                    print(f"  ⚠ 回退到单独生成模式...")
                    # 回退到单独生成
                    for idx, group_chunks in enumerate(batch_groups):
                        meta_info = batch_meta[idx]
                        try:
                            abstract_text = generate_abstract_with_llm(list(group_chunks), model_name)
                        except Exception as e2:
                            print(f"    ✗ 单独生成abstract {meta_info['pair_id']} 也失败: {e2}")
                            # 最终回退到简单合并
                            abstract_text = "\n".join(group_chunks)
                        
                        meta = {
                            "type": "tree_node",
                            "pair_id": meta_info["pair_id"],
                            "chunk_ids": meta_info["chunk_ids"],
                            "covered_chunks": meta_info["chunk_ids"],
                            "group_size": len(meta_info["chunk_ids"]),
                            "bridge_index_version": BRIDGE_INDEX_VERSION,
                        }
                        if meta_info["file_source"]:
                            meta["source_file"] = meta_info["file_source"]
                        # 保存子文件夹路径（优先使用，用于后续查询）
                        if meta_info.get("subfolder_path"):
                            meta["subfolder_path"] = meta_info["subfolder_path"]
                        
                        items.append({
                            "text": abstract_text,
                            "meta": meta
                        })
    else:
        # 不使用LLM，简单合并
        for related_chunk_ids in group_specs:
            group_chunks = [chunks[index] for index in related_chunk_ids]
            first_chunk_id = related_chunk_ids[0]

            abstract_text = "\n".join(group_chunks)
            
            meta = {
                "type": "tree_node",
                "pair_id": pair_id,
                "chunk_ids": related_chunk_ids,
                "covered_chunks": related_chunk_ids,
                "group_size": len(related_chunk_ids),
                "bridge_index_version": BRIDGE_INDEX_VERSION,
            }
            if first_chunk_id in chunk_id_to_file:
                meta["source_file"] = chunk_id_to_file[first_chunk_id]
            # 保存子文件夹路径（优先使用，用于后续查询）
            if first_chunk_id in chunk_id_to_subfolder:
                meta["subfolder_path"] = chunk_id_to_subfolder[first_chunk_id]
            
            items.append({
                "text": abstract_text,
                "meta": meta
            })
            pair_id += 1

    return items


def build_index_on_chunks(chunks: list[str], batch_size: int = 100, target_dir: str = None, file_chunks_map: dict[str, list[str]] = None, chunks_per_node: int = 5):
    # 确保使用LLM生成abstract，不要简单合并
    import os
    model_name = os.environ.get("MODEL_NAME", "ep-20251221235820-5h6l2")
    print(f"开始生成abstracts并构建向量数据库...")
    items = expand_chunks_to_tree_nodes(chunks, use_llm_summary=True, model_name=model_name, file_chunks_map=file_chunks_map, chunks_per_node=chunks_per_node)
    print(f"✓ 完成abstracts生成，共生成 {len(items)} 个items（包括raw_chunks和tree_nodes）")
    
    # 统计items类型
    raw_chunk_count = sum(1 for item in items if item.get('meta', {}).get('type') == 'raw_chunk')
    tree_node_count = sum(1 for item in items if item.get('meta', {}).get('type') == 'tree_node')
    print(f"  - Raw chunks: {raw_chunk_count}")
    print(f"  - Tree nodes (abstracts): {tree_node_count}")
    
    print(f"开始加载embedding模型...")
    batch_size = 64
    model = get_embed_model()
    dim = model.get_sentence_embedding_dimension()
    assert isinstance(dim, int), "Cannot get embedding dimension"
    print(f"✓ Embedding模型加载完成，维度: {dim}")

    # VecDB requires a directory path as first argument
    import tempfile
    import os
    # 如果提供了目标目录，直接使用；否则使用临时目录
    if target_dir:
        db_dir = target_dir
    else:
        # 使用进程ID确保临时目录唯一，并与load_vec_db的查找逻辑匹配
        db_dir = os.path.join(tempfile.gettempdir(), f"vec_db_temp_{os.getpid()}")
    os.makedirs(db_dir, exist_ok=True)
    db = RagVecDB(db_dir)
    # Create table with dimension
    table_name = "default_table"
    db.create_table_if_not_exists(table_name, dim)

    print(f"开始生成embeddings并保存到数据库（共 {len(items)} 个items，分 {(len(items) + batch_size - 1) // batch_size} 批）...")
    for i in tqdm(range(0, len(items), batch_size)):
        i_end = min(len(items), i + batch_size)
        batch = items[i:i_end]
        texts = [it["text"] for it in batch]
        vecs = model.encode(texts, normalize_embeddings=True)
        # batch_add requires key, vec_list, metadata_list
        vec_list = vecs.tolist()
        metadata_list = [
            {
                "content": it["text"] if os.getenv("BRIDGE_STRICT_LLM") == "1" else it["text"][:1000],
                "title": it["text"][:200] if len(it["text"]) > 200 else it["text"],  # 限制长度
                **{k: str(v) for k, v in it["meta"].items()},  # 确保所有值都是字符串
            }
            for it in batch
        ]
        db.batch_add(table_name, vec_list, metadata_list)
    
    print(f"✓ 所有items已保存到数据库，开始保存数据库...")
    
    # Store table_name - use a wrapper or store in a global dict
    # Since VecDB doesn't allow setting attributes, we'll use a module-level dict
    if not hasattr(build_index_on_chunks, '_db_table_map'):
        build_index_on_chunks._db_table_map = {}
    build_index_on_chunks._db_table_map[id(db)] = table_name

    return db


vec_db_cache_dir = "vec_db_cache/"


def ensure_vec_db_cache_dir():
    if not os.path.exists(vec_db_cache_dir):
        os.mkdir(vec_db_cache_dir)


def cache_path_for_key(key: str):
    ensure_vec_db_cache_dir()
    return os.path.join(vec_db_cache_dir, f"{key}.db")


def load_vec_db(key: str, dir_or_file: str, chunks_per_node: int = 5, entities_file_name=None):
    if entities_file_name is not None:
        from rag_base.semantic_index import load_or_build_weighted_index
        db = load_or_build_weighted_index(key, dir_or_file, entities_file_name, chunks_per_node)
        if not hasattr(load_vec_db, '_db_table_map'):
            load_vec_db._db_table_map = {}
        load_vec_db._db_table_map[id(db)] = db.get_all_keys()[0]
        return db
    index_path = cache_path_for_key(key)
    if os.path.exists(index_path) and os.path.isdir(index_path):
        # VecDB uses directory path directly
        # 尝试加载数据库，如果遇到锁冲突，尝试清理锁文件后重试
        try:
            db = RagVecDB(index_path)
        except RuntimeError as e:
            if "Failed to acquire lock" in str(e):
                # 锁冲突：可能是残留的锁文件，尝试清理后重试
                lock_file = os.path.join(index_path, "db.lock")
                if os.path.exists(lock_file):
                    print(f"⚠ 检测到锁冲突，尝试清理残留的锁文件: {lock_file}")
                    try:
                        os.remove(lock_file)
                        print(f"✓ 已删除锁文件，重试加载数据库...")
                        db = RagVecDB(index_path)
                    except Exception as e2:
                        raise RuntimeError(f"清理锁文件后仍然无法加载数据库: {e2}。请确保没有其他进程正在使用该数据库。")
                else:
                    raise RuntimeError(f"无法获取数据库锁，但未找到锁文件。可能的原因：1) 另一个进程正在使用该数据库；2) 数据库文件损坏。错误: {e}")
            else:
                raise
        # Store table_name in module-level dict
        if not hasattr(load_vec_db, '_db_table_map'):
            load_vec_db._db_table_map = {}
        keys = db.get_all_keys()
        
        # 检查数据库是否为空（没有keys或记录数为0）
        is_empty = False
        if not keys:
            is_empty = True
        else:
            table_name = keys[0]
            try:
                record_count = db.get_len(table_name)
                if record_count == 0:
                    is_empty = True
            except:
                # 如果无法获取记录数，尝试检查文件大小
                db_file = os.path.join(index_path, f"{table_name}.db")
                if os.path.exists(db_file):
                    file_size = os.path.getsize(db_file)
                    if file_size < 1000:  # 小于1KB认为是空数据库
                        is_empty = True
                else:
                    is_empty = True
        
        if is_empty:
            print(f"⚠ 检测到数据库为空，将重新构建...")
            import shutil
            shutil.rmtree(index_path, ignore_errors=True)
            # 继续执行构建流程
        else:
            if keys:
                load_vec_db._db_table_map[id(db)] = keys[0]
            else:
                load_vec_db._db_table_map[id(db)] = "default_table"
            return db

    # Build new database - 直接在目标位置构建，避免移动文件的问题
    print(f"正在从路径收集chunks: {dir_or_file}")
    chunks = collect_chunks(dir_or_file)
    print(f"收集到 {len(chunks)} 个chunks")
    
    if len(chunks) == 0:
        raise ValueError(f"从路径 {dir_or_file} 收集到0个chunks，请检查路径是否正确")
    
    # 获取文件到chunks的映射
    file_chunks_map = None
    if os.path.isdir(dir_or_file):
        # 从目录构建（MedQA等）
        if hasattr(collect_chunks_from_dir, '_file_chunks_map'):
            file_chunks_map = collect_chunks_from_dir._file_chunks_map.get(dir_or_file)
    else:
        # 从单个文件构建（DART、TriviaQA等）
        # DART数据集按source字段分组
        if hasattr(collect_chunks_from_file, '_file_chunks_map'):
            file_chunks_map = collect_chunks_from_file._file_chunks_map.get(dir_or_file)
    
    # 确保目标目录不存在或为空
    if os.path.exists(index_path):
        import shutil
        shutil.rmtree(index_path, ignore_errors=True)
    os.makedirs(index_path, exist_ok=True)
    
    # 直接在目标位置构建数据库
    db = build_index_on_chunks(chunks, target_dir=index_path, file_chunks_map=file_chunks_map, chunks_per_node=chunks_per_node)
    
    # 确保保存完成
    try:
        db.force_save()
        # 等待一下确保文件写入完成
        import time
        time.sleep(0.5)
    except Exception as e:
        print(f"Warning: force_save failed: {e}")
    
    # Get table_name from the map
    db_id = id(db)
    if hasattr(build_index_on_chunks, '_db_table_map'):
        table_name = build_index_on_chunks._db_table_map.get(db_id, "default_table")
    else:
        # 如果没有map，尝试从db获取
        keys = db.get_all_keys()
        table_name = keys[0] if keys else "default_table"
    
    # Store table_name for the db instance
    if not hasattr(load_vec_db, '_db_table_map'):
        load_vec_db._db_table_map = {}
    load_vec_db._db_table_map[id(db)] = table_name
    
    # 验证数据库已正确保存
    try:
        keys_after_save = db.get_all_keys()
        if keys_after_save:
            print(f"✓ 数据库已保存，表名: {keys_after_save[0]}, 记录数: {db.get_len(keys_after_save[0])}")
        else:
            print(f"⚠ 警告：数据库保存后未找到表")
    except Exception as e:
        print(f"⚠ 警告：验证数据库保存时出错: {e}")
    
    return db
