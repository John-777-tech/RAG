#!/usr/bin/env python
"""
从数据集中提取实体和chunks（不构建实体树）
使用GitHub仓库的build_index.py方法提取chunks
使用spacy NER提取实体（与查询时方法一致）
"""

import sys
import json
import os
import csv
from pathlib import Path
from typing import List, Dict, Set, Tuple
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_base.build_index import load_vec_db, collect_chunks_from_dir as build_index_collect_chunks_from_dir
import spacy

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


def split_string_by_headings(text: str, file_path: str = None):
    """
    按标题分割文本，如果没有标题则按段落分割
    优先按#开头的标题分割，如果没有标题则按空行（段落）分割
    与build_index.py中的逻辑保持一致
    
    Args:
        text: 要分割的文本
        file_path: 文件路径（可选），用于判断文件类型
    """
    print("Use new split method")
    lines = text.split("\n")
    current_block: list[str] = []
    chunks: list[str] = []

    def concat_block():
        if len(current_block) > 0:
            chunk_text = "\n".join(current_block).strip()
            if chunk_text:
                chunks.append(chunk_text)
            current_block.clear()

    # 没有标题：按标题行（不超过5个单词的行）分割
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
                # 标题行也会加入到当前chunk中，继续累积
            
            # 添加标题行到当前chunk（如果chunk < min，标题行会归入当前chunk；如果chunk >= min，标题行会作为新chunk的开始）
            current_chunk.append(line)
        else:
            # 不是标题行，添加到当前chunk
            current_chunk.append(line)
            
            # 检查当前chunk是否超过max，如果超过则强制分割
            current_chunk_text = get_current_chunk_text()
            if len(current_chunk_text) > max_chunk_size:
                # 强制分割：保留最后一部分，前面的部分保存
                # 简单策略：保留最后max_chunk_size大小的内容
                # 找到合适的分割点（按段落）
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
    
    return chunks


def collect_chunks_from_file(file_path: str):
    """
    从文件收集chunks
    与build_index.py中的逻辑保持一致
    """
    with open(file_path, "r", encoding="utf-8") as file:
        data = file.read()
        return split_string_by_headings(data, file_path=file_path)


def collect_chunks_from_dir(dir: str):
    """
    从目录收集chunks（使用本地的split_string_by_headings）
    保留file_chunks_map信息
    """
    chunks: list[str] = []
    file_chunks_map: dict[str, list[str]] = {}  # 记录每个文件的chunks
    # 使用os.walk递归遍历所有子目录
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
    """
    从GitHub仓库的build_index.py复制
    统一的chunks收集接口
    """
    if os.path.isdir(dir_or_file):
        return collect_chunks_from_dir(dir_or_file)
    return collect_chunks_from_file(dir_or_file)


def extract_entities_from_spacy_doc(doc) -> Set[str]:
    """Extract normalized lookup keys from an already parsed spaCy doc."""
    entities = set()

    # 提取所有命名实体
    for ent in doc.ents:
        # 保留常见的实体类型
        if ent.label_ in [
            "PERSON", "ORG", "GPE", "LOC", "EVENT", "WORK_OF_ART",
            "LAW", "LANGUAGE", "PRODUCT", "MONEY", "DATE", "TIME", "PERCENT",
            "PER", "MISC",  # 中文模型标签
        ]:
            # Entity files are line-oriented.  PDF/text extraction can leave
            # embedded newlines and control characters (for example ``\x07``)
            # inside a spaCy span, which would silently turn one entity into
            # several lookup keys.  Normalize every span before deduplication.
            printable_text = "".join(
                character if character.isprintable() else " "
                for character in ent.text
            )
            entity_text = " ".join(printable_text.split())
            if len(entity_text) > 1:
                entities.add(entity_text)

    return entities


def extract_entities_with_spacy(text: str, nlp) -> Set[str]:
    """使用spacy NER提取实体（与查询时的方法一致）"""
    return extract_entities_from_spacy_doc(nlp(text))


def extract_chunks_from_medqa(textbooks_dir: str, max_samples: int = None) -> List[str]:
    """从MedQA textbooks目录中提取chunks（源文档文本）
    
    注意：应该直接从textbooks目录提取，而不是从QA JSON文件提取。
    QA数据只用于评估，不用于构建知识库。
    
    Args:
        textbooks_dir: textbooks目录路径（包含en、zh_paragraph等子目录）
        max_samples: 最大处理样本数（限制处理的文件数）
    """
    import os
    from rag_base.build_index import collect_chunks_from_file
    
    if not os.path.isdir(textbooks_dir):
        raise ValueError(f"MedQA需要提供textbooks目录路径，当前路径不存在: {textbooks_dir}")
    
    chunks = []
    
    # 遍历所有子目录（en, zh_paragraph, zh_sentence等）
    for root, dirs, files in os.walk(textbooks_dir):
        for filename in files:
            if filename.endswith('.txt'):
                file_path = os.path.join(root, filename)
                file_chunks = collect_chunks_from_file(file_path)
                chunks.extend(file_chunks)
                
                if max_samples and len(chunks) >= max_samples:
                    chunks = chunks[:max_samples]
                    print(f"✓ 从MedQA textbooks目录提取了 {len(chunks)} 个chunks（达到max_samples限制）")
                    return chunks
    
    if max_samples:
        chunks = chunks[:max_samples]
    
    print(f"✓ 从MedQA textbooks目录提取了 {len(chunks)} 个chunks（从源文档，而非QA数据）")
    return chunks


def extract_chunks_from_dart(dataset_path: str, max_samples: int = None) -> Tuple[List[str], Dict[int, str]]:
    """从DART数据集中提取chunks（源文档文本）和source信息
    
    Debug：这里应该从annotations[0].text提取源文档，而不是从answer字段（answer是sampleQA的答案）
    
    Returns:
        (chunks, chunk_to_source): chunks列表和chunk_id到source的映射
    """
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    chunks = []
    chunk_to_source = {}  # {chunk_id: source}
    
    for idx, item in enumerate(dataset):
        chunk_text = None
        source_key = None
        
        # 优先从annotations[0].text提取（这是源文档）
        if 'annotations' in item and isinstance(item['annotations'], list) and len(item['annotations']) > 0:
            ann = item['annotations'][0]
            if isinstance(ann, dict):
                if 'text' in ann:
                    chunk_text = str(ann['text']).strip()
                # DART原始数据：source字段在annotations中
                if 'source' in ann:
                    source_key = str(ann['source']).strip()
        
        # 如果没有从annotations获取，检查顶层source字段（processed JSON格式）
        if not source_key and 'source' in item:
            source_key = str(item['source']).strip()
        
        if chunk_text and len(chunk_text.strip()) > 0:
            chunks.append(chunk_text)
            # 记录source信息
            if source_key:
                chunk_to_source[len(chunks) - 1] = source_key
    
    if max_samples:
        chunks = chunks[:max_samples]
        # 也限制chunk_to_source
        chunk_to_source = {k: v for k, v in chunk_to_source.items() if k < max_samples}
    
    print(f"✓ 从DART数据集提取了 {len(chunks)} 个chunks（从源文档，而非answer字段）")
    if chunk_to_source:
        unique_sources = set(chunk_to_source.values())
        print(f"  - 包含 {len(unique_sources)} 个不同的source: {list(unique_sources)[:5]}{'...' if len(unique_sources) > 5 else ''}")
    
    return chunks, chunk_to_source


def extract_chunks_from_aalcr(chunks_file: str, max_samples: int = None) -> tuple[List[str], dict]:
    """从已有的 aa_lcr chunks JSON 文件中读取chunks
    
    Args:
        chunks_file: chunks JSON 文件路径或目录路径
        max_samples: 最大处理样本数（限制处理的chunk数量）
    
    Returns:
        (chunks列表, file_chunks_map): chunks列表和文件到chunks的映射
    """
    if os.path.isdir(chunks_file):
        # 如果是目录，使用本地的collect_chunks_from_dir（使用本地的split_string_by_headings，保留file_chunks_map）
        print(f"✓ 从aa_lcr目录读取chunks: {chunks_file}")
        chunks = collect_chunks_from_dir(chunks_file)
        if max_samples:
            chunks = chunks[:max_samples]
        print(f"✓ 从aa_lcr目录读取了 {len(chunks)} 个chunks")
        # 获取file_chunks_map
        file_chunks_map = None
        if hasattr(collect_chunks_from_dir, '_file_chunks_map'):
            file_chunks_map = collect_chunks_from_dir._file_chunks_map.get(chunks_file)
        return chunks, file_chunks_map
    
    if not os.path.exists(chunks_file):
        raise ValueError(f"aa_lcr chunks文件不存在: {chunks_file}")
    
    with open(chunks_file, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    if not isinstance(chunks, list):
        raise ValueError(f"aa_lcr chunks文件格式错误，应该是JSON数组")
    
    if max_samples:
        chunks = chunks[:max_samples]
    
    print(f"✓ 从aa_lcr chunks文件读取了 {len(chunks)} 个chunks")
    return chunks, None  # 从JSON文件读取时，没有file_chunks_map


def extract_chunks_from_triviaqa(evidence_dir: str, max_samples: int = None) -> tuple[List[str], dict[int, str]]:
    """从TriviaQA wikipedia目录中提取chunks（源文档文本）
    
    注意：应该直接从wikipedia文档目录提取，而不是从QA JSON文件提取。
    QA数据只用于评估，不用于构建知识库。
    只处理wikipedia目录，不处理web目录。
    
    Args:
        evidence_dir: evidence目录路径或wikipedia目录路径
                    如果传入evidence目录，会自动使用其中的wikipedia子目录
        max_samples: 最大处理样本数（限制处理的文件数）
    
    Returns:
        (chunks, chunk_to_file): chunks列表和chunk_id到文件名的映射
    """
    import os
    from rag_base.build_index import collect_chunks_from_file
    
    # 如果传入的是evidence目录，自动转换为wikipedia目录
    if os.path.isdir(evidence_dir):
        # 检查是否是wikipedia目录（包含.txt文件或子目录）
        has_txt_files = any(f.endswith('.txt') for f in os.listdir(evidence_dir) if os.path.isfile(os.path.join(evidence_dir, f)))
        if not has_txt_files:
            # 可能是evidence目录，尝试查找wikipedia子目录
            wikipedia_dir = os.path.join(evidence_dir, "wikipedia")
            if os.path.exists(wikipedia_dir):
                evidence_dir = wikipedia_dir
                print(f"  检测到evidence目录，自动使用wikipedia子目录: {evidence_dir}")
    
    if not os.path.isdir(evidence_dir):
        raise ValueError(f"TriviaQA需要提供wikipedia目录路径，当前路径不存在: {evidence_dir}")
    
    chunks = []
    chunk_to_file = {}  # 存储chunk_id到文件名的映射
    chunk_id = 0
    
    # 只从wikipedia目录提取（不再处理web目录）
    print(f"  从wikipedia目录提取chunks: {evidence_dir}")
    for root, dirs, files in os.walk(evidence_dir):
        for filename in files:
            if filename.endswith('.txt'):
                file_path = os.path.join(root, filename)
                # 使用文件名（不含路径）作为标记
                file_name = os.path.splitext(filename)[0]  # 去掉.txt扩展名
                file_chunks = collect_chunks_from_file(file_path)
                
                # 记录每个chunk对应的文件名
                for chunk in file_chunks:
                    chunks.append(chunk)
                    chunk_to_file[chunk_id] = file_name
                    chunk_id += 1
                
                if max_samples and len(chunks) >= max_samples:
                    chunks = chunks[:max_samples]
                    # 更新chunk_to_file，只保留前max_samples个
                    chunk_to_file = {k: v for k, v in chunk_to_file.items() if k < max_samples}
                    print(f"✓ 从TriviaQA wikipedia目录提取了 {len(chunks)} 个chunks（达到max_samples限制）")
                    return chunks, chunk_to_file
    
    if max_samples:
        chunks = chunks[:max_samples]
        chunk_to_file = {k: v for k, v in chunk_to_file.items() if k < max_samples}
    
    print(f"✓ 从TriviaQA wikipedia目录提取了 {len(chunks)} 个chunks（从源文档，而非QA数据）")
    return chunks, chunk_to_file


def build_entities_file_from_dataset(
    dataset_path: str, 
    output_path: str, 
    dataset_type: str = "auto",
    max_samples: int = 500,
    chunks: List[str] = None
):
    """
    从数据集提取实体并建立关系（不构建实体树）
    使用spacy NER提取实体（与查询时的方法一致）
    
    Args:
        dataset_path: 数据集JSON文件路径或chunks文件路径（如果是MedQA从textbooks提取）
        output_path: 输出实体关系文件路径
        dataset_type: 数据集类型
        max_samples: 最大处理样本数
        chunks: 如果提供了chunks列表，直接从中提取实体（用于MedQA从textbooks提取的情况）
    """
    print(f"正在从数据集提取实体关系（数据集类型: {dataset_type}）...")
    
    # 加载spacy模型
    try:
        if dataset_type in ["medqa", "dart"]:
            nlp = spacy.load(
                "en_core_web_sm",
                disable=["tagger", "parser", "attribute_ruler", "lemmatizer"],
            )
            print("✓ 使用spacy英文模型 (en_core_web_sm)")
        else:
            nlp = spacy.load(
                "en_core_web_sm",
                disable=["tagger", "parser", "attribute_ruler", "lemmatizer"],
            )
            print("✓ 使用spacy英文模型 (en_core_web_sm)")
    except Exception as e:
        raise RuntimeError(f"加载spacy模型失败: {e}")
    
    # 如果提供了chunks，直接从中提取实体（MedQA从textbooks提取的情况）
    if chunks:
        print(f"从提供的chunks列表提取实体（共 {len(chunks)} 个chunks）...")
        all_entities = set()
        text_samples = [
            chunk[:2000]
            for chunk in chunks
            if chunk and len(chunk.strip()) > 0
        ]
        processed_count = 0
        # nlp.pipe avoids one Python/model call per chunk and is materially
        # faster on the 160k+ MedQA textbook corpus while producing the same
        # NER output as nlp(text) for each individual sample.
        spacy_processes = max(1, int(os.getenv("SPACY_N_PROCESS", "1")))
        for doc in nlp.pipe(
            text_samples,
            batch_size=128,
            n_process=spacy_processes,
        ):
            all_entities.update(extract_entities_from_spacy_doc(doc))
            processed_count += 1
            if processed_count % 1000 == 0:
                print(f"  已处理 {processed_count} 个chunks，提取到 {len(all_entities)} 个唯一实体...")
        
        print(f"✓ 使用spacy NER提取了 {len(all_entities)} 个唯一实体")
        
        # 保存实体列表文件
        entities_output_path = output_path.replace('_entities.csv', '_entities_list.txt')
        os.makedirs(os.path.dirname(entities_output_path) or '.', exist_ok=True)
        with open(entities_output_path, 'w', encoding='utf-8') as f:
            for entity in sorted(all_entities):
                f.write(f"{entity}\n")
        print(f"✓ 实体列表已保存到: {entities_output_path} (共 {len(all_entities)} 个实体)")
        return entities_output_path
    
    # 否则从JSON文件提取
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    if max_samples:
        dataset = dataset[:max_samples]
    
    all_entities = set()
    relations = set()
    
    # 根据数据集类型选择正确的字段（应该从源文档提取，而不是answer字段）
    # 注意：这里不应该从answer字段提取实体，因为answer是sampleQA的答案，不是知识库文档
    processed_count = 0
    for item in dataset:
        text = None
        
        if dataset_type == "medqa":
            # MedQA：应该从textbooks目录提取，不应该从JSON的answer字段提取
            # 如果到了这里，说明没有提供chunks参数，这是错误的用法
            print("Warning: MedQA应该从textbooks目录提取chunks，不应该从JSON的answer字段提取实体")
            # Fallback：尝试从context或其他字段
            text = item.get('context', item.get('text', ''))
        elif dataset_type == "dart":
            # DART：应该从annotations[0].text提取（源文档）
            if 'annotations' in item and isinstance(item['annotations'], list) and len(item['annotations']) > 0:
                ann = item['annotations'][0]
                if isinstance(ann, dict) and 'text' in ann:
                    text = str(ann['text']).strip()
            # Fallback：如果没有annotations，尝试其他字段（但不应该用answer）
            if not text:
                text = item.get('text', item.get('target', ''))
        elif dataset_type == "triviaqa":
            # TriviaQA：应该从context或evidence提取（源文档）
            text = item.get('context', item.get('Context', ''))
            if not text:
                text = item.get('evidence', item.get('Evidence', ''))
            if not text:
                text = item.get('text', item.get('document', item.get('passage', '')))
        else:
            print("Warning: 自动检测数据集类型失败")
        
        if text and len(text.strip()) > 0:
            text_sample = text[:1000] if len(text) > 1000 else text
            entities = extract_entities_with_spacy(text_sample, nlp)
            all_entities.update(entities)
            processed_count += 1
            
            if processed_count % 100 == 0:
                print(f"  已处理 {processed_count} 条，提取到 {len(all_entities)} 个唯一实体...")
    
    if processed_count == 0:
        print("✗ 无法从数据集中提取文本，请检查数据集格式或使用chunks参数")
        return None
    
    print(f"✓ 使用spacy NER提取了 {len(all_entities)} 个唯一实体")
    
    # 创建基于文本的简单关系
    print("创建基于共现关系的实体关系...")
    entities_list = list(all_entities)[:100]  # 限制实体数量
    
    # 从数据集中查找共现的实体（使用正确的字段）
    processed_count = min(200, len(dataset))
    for item in dataset[:processed_count]:
        text = None
        
        # 使用与上面相同的逻辑提取文本
        if dataset_type == "dart":
            if 'annotations' in item and isinstance(item['annotations'], list) and len(item['annotations']) > 0:
                ann = item['annotations'][0]
                if isinstance(ann, dict) and 'text' in ann:
                    text = str(ann['text']).strip().lower()
            if not text:
                text = item.get('text', item.get('target', '')).lower()
        elif dataset_type == "triviaqa":
            text = item.get('context', item.get('Context', '')).lower()
            if not text:
                text = item.get('evidence', item.get('Evidence', '')).lower()
            if not text:
                text = item.get('text', item.get('document', item.get('passage', ''))).lower()
        else:
            text = item.get('context', item.get('text', '')).lower()
        
        if not text:
            continue
            
        entities_in_text = [e for e in entities_list if e.lower() in text]
        
        # 创建共现实体之间的关系
        for i, e1 in enumerate(entities_in_text[:5]):
            for e2 in entities_in_text[i+1:i+3]:
                if e1 != e2:
                    relations.add((e1, e2))
    
    # 如果还是不够，创建一些层级关系
    if len(relations) < 50:
        print("实体关系数量不足，创建基于长度的层级关系...")
        entities_sorted = sorted(entities_list, key=len, reverse=True)[:30]
        for i in range(len(entities_sorted) - 1):
            relations.add((entities_sorted[i], entities_sorted[i+1]))
    
    # 保存实体列表文件
    entities_output_path = output_path.replace('_entities.csv', '_entities_list.txt')
    os.makedirs(os.path.dirname(entities_output_path) or '.', exist_ok=True)
    with open(entities_output_path, 'w', encoding='utf-8') as f:
        for entity in sorted(all_entities):
            f.write(f"{entity}\n")
    print(f"✓ 实体列表已保存到: {entities_output_path} (共 {len(all_entities)} 个实体)")
    
    # 不再保存实体关系文件
    print(f"✓ 提取完成，未保存实体关系（仅保存实体列表）")
    
    return entities_output_path


def prepare_chunks_file(chunks: List[str], output_file: str, chunk_to_file: dict[int, str] = None, add_file_markers: bool = False, file_chunks_map: dict = None, original_dir: str = None):
    """将chunks保存为文本文件，以便load_vec_db使用
    
    Args:
        chunks: chunks列表
        output_file: 输出文件路径
        chunk_to_file: chunk_id到文件名的映射（可选）
        add_file_markers: 是否添加BEGIN/END OF TXT标记（仅对TriviaQA有效）
        file_chunks_map: 文件到chunks的映射（用于恢复metadata）
        original_dir: 原始目录路径（用于恢复metadata）
    """
    os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
    
    # 将chunks合并为一个文档，使用标题分隔（按照GitHub的方法）
    with open(output_file, 'w', encoding='utf-8') as f:
        current_file = None
        for i, chunk in enumerate(chunks):
            # 如果启用文件标记且提供了chunk_to_file映射
            if add_file_markers and chunk_to_file is not None:
                file_name = chunk_to_file.get(i)
                if file_name and file_name != current_file:
                    # 如果文件切换了，先结束上一个文件（如果不是第一个chunk）
                    if current_file is not None:
                        f.write(f"END OF TXT {current_file}\n\n")
                    # 开始新文件
                    f.write(f"BEGIN OF TXT {file_name}\n\n")
                    current_file = file_name
            
            f.write(f"# Chunk {i}\n")
            f.write(chunk)
            f.write("\n\n")
        
        # 如果启用了文件标记，在最后添加END标记
        if add_file_markers and current_file is not None:
            f.write(f"END OF TXT {current_file}\n")
    
    # 保存metadata JSON文件（用于恢复source_file和subfolder_path）
    metadata_file = output_file.replace('.txt', '_metadata.json')
    metadata = {
        "file_chunks_map": file_chunks_map,
        "original_dir": original_dir,
        "chunk_to_file": chunk_to_file,
        "total_chunks": len(chunks)
    }
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    print(f"✓ Chunks已保存到: {output_file}")
    if file_chunks_map or original_dir:
        print(f"✓ Metadata已保存到: {metadata_file}")


def extract_and_save(dataset_path: str, dataset_type: str, output_dir: str = "./extracted_data", max_samples: int = None, stop_at: int = None, chunks_per_node: int = 5, add_file_markers: bool = False):
    """
    提取实体和chunks并保存（不构建实体树）
    使用spacy NER提取实体（与查询时方法一致）
    
    Args:
        dataset_path: 数据集JSON文件路径
        dataset_type: 数据集类型 ('medqa', 'dart', 'triviaqa', 'auto')
        output_dir: 输出目录
        max_samples: 最大处理样本数
        stop_at: 执行到哪一步停止 (1=提取chunks, 2=保存chunks, 3=构建向量数据库, 4=提取实体)
        chunks_per_node: 固定窗口兼容模式大小（论文默认5）
        add_file_markers: 是否在TriviaQA chunks中添加BEGIN/END OF TXT标记（默认False）
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 确定输出文件名和vec_db_key
    if dataset_type == "medqa" and os.path.isdir(dataset_path):
        dataset_name = "medqa"
    else:
        dataset_name = os.path.splitext(os.path.basename(dataset_path))[0]
    entities_file = os.path.join(output_dir, f"{dataset_name}_entities.csv")
    chunks_file = os.path.join(output_dir, f"{dataset_name}_chunks.txt")
    vec_db_key = dataset_name
    
    print("=" * 80)
    print(f"提取 {dataset_type} 数据集的实体和chunks")
    print("=" * 80)
    
    # 1. 提取chunks（从正确的源提取）
    print(f"\n步骤1: 提取chunks...")
    chunk_to_source = {}  # 用于存储chunk_id到source的映射（DART使用）
    chunk_to_file = {}  # 用于存储chunk_id到文件名的映射（TriviaQA使用）
    original_dataset_path = dataset_path  # 保存原始路径，用于后续构建向量数据库
    file_chunks_map = None  # 用于存储file_chunks_map（aa_lcr从目录提取时使用）
    if dataset_type == "aa_lcr":
        # aa_lcr: 可以是目录（从目录提取）或JSON文件（从JSON读取）
        if os.path.isdir(dataset_path):
            # 如果是目录，直接从目录提取chunks（保留source信息）
            print(f"从aa_lcr目录提取chunks: {dataset_path}")
            chunks, file_chunks_map = extract_chunks_from_aalcr(dataset_path, max_samples)
        else:
            # 如果是文件，从JSON文件读取chunks
            if not os.path.exists(dataset_path):
                # 尝试默认路径
                default_chunks_file = os.path.join(output_dir, "aalcr_chunks.json")
                if os.path.exists(default_chunks_file):
                    dataset_path = default_chunks_file
                    original_dataset_path = dataset_path
                    print(f"使用默认aa_lcr chunks文件: {dataset_path}")
                else:
                    raise ValueError(f"aa_lcr需要提供目录或chunks JSON文件路径，当前路径不存在: {dataset_path}")
            
            print(f"从aa_lcr chunks文件读取chunks: {dataset_path}")
            chunks, file_chunks_map = extract_chunks_from_aalcr(dataset_path, max_samples)
    elif dataset_type == "medqa":
        # MedQA: 从textbooks目录提取（每个txt文件对应一棵树）
        # dataset_path应该是textbooks目录路径，而不是JSON文件路径
        if not os.path.isdir(dataset_path):
            # 如果没有提供目录，尝试默认路径
            default_path = "./datasets/unified/Med_data_clean/textbooks"
            if os.path.exists(default_path):
                dataset_path = default_path
                print(f"使用默认MedQA textbooks目录: {dataset_path}")
            else:
                raise ValueError(f"MedQA需要提供textbooks目录路径，当前路径不存在: {dataset_path}")
        
        print(f"从MedQA textbooks目录提取chunks: {dataset_path}")
        chunks = extract_chunks_from_medqa(dataset_path, max_samples)
    elif dataset_type == "dart":
        # DART: 从JSON文件提取chunks（从annotations[0].text，不是answer字段）
        chunks, chunk_to_source = extract_chunks_from_dart(dataset_path, max_samples)
    elif dataset_type == "triviaqa":
        # TriviaQA: 直接从wikipedia目录提取chunks（不涉及QA数据）
        # dataset_path可以是evidence目录或wikipedia目录路径，如果不是目录则尝试默认路径
        if not os.path.isdir(dataset_path):
            # 如果没有提供目录，尝试默认路径（wikipedia目录）
            default_path = "./datasets/trivial_official/evidence/wikipedia"
            if os.path.exists(default_path):
                dataset_path = default_path
                print(f"使用默认TriviaQA wikipedia目录: {dataset_path}")
            else:
                # 如果wikipedia目录不存在，尝试evidence目录
                evidence_path = "./datasets/trivial_official/evidence"
                if os.path.exists(evidence_path):
                    dataset_path = evidence_path
                    print(f"使用默认TriviaQA evidence目录（将自动使用wikipedia子目录）: {dataset_path}")
                else:
                    raise ValueError(f"TriviaQA需要提供wikipedia目录路径，当前路径不存在: {dataset_path}")
        
        print(f"从TriviaQA目录提取chunks: {dataset_path}")
        chunks, chunk_to_file = extract_chunks_from_triviaqa(dataset_path, max_samples)
    else:
        # 自动检测
        print("自动检测数据集类型...")
        # 如果是目录，尝试作为MedQA、TriviaQA或aa_lcr处理
        if os.path.isdir(dataset_path):
            # 检查是否是textbooks目录（MedQA）
            if 'textbooks' in dataset_path or os.path.exists(os.path.join(dataset_path, 'en')) or os.path.exists(os.path.join(dataset_path, 'zh_paragraph')):
                chunks = extract_chunks_from_medqa(dataset_path, max_samples)
            # 检查是否是evidence目录或wikipedia目录（TriviaQA）
            elif 'evidence' in dataset_path or 'wikipedia' in dataset_path or os.path.exists(os.path.join(dataset_path, 'wikipedia')):
                chunks, chunk_to_file = extract_chunks_from_triviaqa(dataset_path, max_samples)
            # 检查是否是lcr目录（aa_lcr）
            elif 'lcr' in dataset_path.lower() or any(os.path.isdir(os.path.join(dataset_path, d)) for d in ['Academia', 'Company_Documents', 'Government_Consultations', 'Industry_Reports', 'Legal', 'Marketing', 'Survey_Reports']):
                print(f"检测到aa_lcr目录结构，从目录提取chunks")
                chunks, file_chunks_map = extract_chunks_from_aalcr(dataset_path, max_samples)
                dataset_type = "aa_lcr"  # 设置数据集类型
                original_dataset_path = dataset_path  # 确保original_dataset_path被设置
            else:
                raise ValueError(f"无法自动检测目录类型，请明确指定 --dataset-type")
        # 如果是JSON文件，检查字段
        else:
            with open(dataset_path, 'r', encoding='utf-8') as f:
                sample = json.load(f)
                if isinstance(sample, list) and len(sample) > 0:
                    first_item = sample[0]
                    if 'annotations' in first_item:
                        chunks, chunk_to_source = extract_chunks_from_dart(dataset_path, max_samples)
                    elif 'context' in first_item:
                        # 如果JSON包含context，可能是旧的TriviaQA格式，提示用户使用evidence目录
                        raise ValueError("TriviaQA应该从evidence目录提取，而不是JSON文件。请使用 --dataset ./datasets/trivial_official/evidence")
                    else:
                        raise ValueError("无法自动检测数据集类型，请明确指定 --dataset-type")
                else:
                    chunks = []
    
    # 确保chunk_to_file在所有情况下都被初始化
    if 'chunk_to_file' not in locals():
        chunk_to_file = {}
    
    if not chunks:
        print("✗ 未能提取到chunks")
        return
    
    if stop_at == 1:
        print(f"\n[停止] 已执行到步骤1（提取chunks），共提取 {len(chunks)} 个chunks")
        print(f"输出预览（前3个chunks）:")
        for i, chunk in enumerate(chunks[:3]):
            print(f"\n--- Chunk {i+1} (前200字符) ---")
            print(chunk[:200] + "..." if len(chunk) > 200 else chunk)
        return
    
    # 2. 保存chunks为文本文件（用于实体提取等）
    print(f"\n步骤2: 保存chunks到文件...")
    # 对于aa_lcr，如果chunks文件已存在，可以跳过（但会在步骤3中检查并转换）
    if dataset_type == "aa_lcr" and os.path.exists(chunks_file):
        print(f"  aa_lcr chunks文件已存在: {chunks_file}，跳过保存步骤")
    else:
        # 只有TriviaQA且启用标记时才传递chunk_to_file
        if dataset_type == "triviaqa" and add_file_markers:
            prepare_chunks_file(chunks, chunks_file, chunk_to_file=chunk_to_file, add_file_markers=True, file_chunks_map=file_chunks_map, original_dir=original_dataset_path if os.path.isdir(original_dataset_path) else None)
        else:
            prepare_chunks_file(chunks, chunks_file, file_chunks_map=file_chunks_map, original_dir=original_dataset_path if os.path.isdir(original_dataset_path) else None)
    
    if stop_at == 2:
        print(f"\n[停止] 已执行到步骤2（保存chunks），文件已保存到: {chunks_file}")
        return
    
    # 3. 构建向量数据库（使用GitHub的方法）
    print(f"\n步骤3: 构建向量数据库 (key: {vec_db_key})...")
    print("注意：如果数据库已存在，将直接加载")
    
    try:
        # 根据数据集类型选择正确的数据源
        if dataset_type == "aa_lcr":
            # aa_lcr: 优先使用已提取的chunks文件，确保前后一致
            # 如果chunks_file存在，从chunks文件构建（使用已提取的chunks，确保和前面提取的一致）
            if os.path.exists(chunks_file):
                print(f"  aa_lcr数据集：从已提取的chunks文件构建向量数据库（使用步骤1提取的{len(chunks)}个chunks，每个abstract对应{chunks_per_node}个chunks）")
                db = load_vec_db(vec_db_key, chunks_file, chunks_per_node=chunks_per_node)
            elif os.path.isdir(original_dataset_path):
                # 如果chunks文件不存在，从目录直接构建（保留source信息）
                print(f"  aa_lcr数据集：从目录构建向量数据库（每个txt文件将构建一棵树，每个abstract对应{chunks_per_node}个chunks，保留source信息）")
                db = load_vec_db(vec_db_key, original_dataset_path, chunks_per_node=chunks_per_node)  # 使用目录路径
            else:
                # 从chunks.txt文件构建（需要先将JSON转换为txt格式）
                if not os.path.exists(chunks_file):
                    print(f"  将aa_lcr chunks从JSON格式转换为txt格式...")
                    prepare_chunks_file(chunks, chunks_file)
                print(f"  aa_lcr数据集：从chunks文件构建向量数据库（每个abstract对应{chunks_per_node}个chunks）")
                db = load_vec_db(vec_db_key, chunks_file, chunks_per_node=chunks_per_node)
        elif dataset_type == "medqa" and os.path.isdir(dataset_path):
            # MedQA: 从textbooks目录直接构建（每个txt文件一棵树）
            print(f"  MedQA数据集：从textbooks目录构建向量数据库（每个txt文件将构建一棵树，每个abstract对应{chunks_per_node}个chunks）")
            db = load_vec_db(vec_db_key, dataset_path, chunks_per_node=chunks_per_node)  # 使用目录路径
        elif dataset_type == "medqa":
            # MedQA: 从textbooks目录直接构建（每个txt文件一棵树）
            print(f"  MedQA数据集：从textbooks目录构建向量数据库（每个txt文件将构建一棵树，每个abstract对应{chunks_per_node}个chunks）")
            db = load_vec_db(vec_db_key, dataset_path, chunks_per_node=chunks_per_node)  # 使用目录路径
        elif dataset_type == "dart":
            # DART: 从JSON文件构建以保留source信息（每个source一棵树）
            print(f"  DART数据集：从JSON文件构建向量数据库（保留source信息，每个source将构建一棵树，每个abstract对应{chunks_per_node}个chunks）")
            db = load_vec_db(vec_db_key, dataset_path, chunks_per_node=chunks_per_node)  # 使用JSON文件
        elif dataset_type == "triviaqa":
            # TriviaQA: 从wikipedia目录直接构建（每个txt文件一棵树）
            # 如果传入的是evidence目录，extract_chunks_from_triviaqa会自动转换为wikipedia目录
            # 但load_vec_db需要直接使用wikipedia目录，所以需要转换
            wikipedia_path = dataset_path
            if os.path.isdir(dataset_path) and not any(f.endswith('.txt') for f in os.listdir(dataset_path) if os.path.isfile(os.path.join(dataset_path, f))):
                # 可能是evidence目录，尝试查找wikipedia子目录
                potential_wikipedia = os.path.join(dataset_path, "wikipedia")
                if os.path.exists(potential_wikipedia):
                    wikipedia_path = potential_wikipedia
            
            print(f"  TriviaQA数据集：从wikipedia目录构建向量数据库（每个txt文件将构建一棵树，每个abstract对应{chunks_per_node}个chunks）")
            db = load_vec_db(vec_db_key, wikipedia_path, chunks_per_node=chunks_per_node)  # 使用wikipedia目录路径
        else:
            # 其他数据集使用chunks.txt
            db = load_vec_db(vec_db_key, chunks_file, chunks_per_node=chunks_per_node)
        print(f"✓ 向量数据库构建/加载完成")
    except Exception as e:
        print(f"✗ 构建向量数据库失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    if stop_at == 3:
        print(f"\n[停止] 已执行到步骤3（构建向量数据库），数据库文件: vec_db_cache/{vec_db_key}.db")
        return
    
    # 4. 提取实体关系（不构建实体树，使用spacy NER）
    print(f"\n步骤4: 提取实体关系（不构建实体树，使用spacy NER）...")
    if dataset_type == "aa_lcr":
        # aa_lcr: 实体已经提取好了，只需要验证文件存在
        entities_list_file = entities_file.replace('_entities.csv', '_entities_list.txt')
        if os.path.exists(entities_list_file):
            print(f"✓ aa_lcr实体文件已存在: {entities_list_file}")
            # 读取并显示实体数量
            with open(entities_list_file, 'r', encoding='utf-8') as f:
                entities = [line.strip() for line in f if line.strip()]
            print(f"  - 共 {len(entities)} 个实体")
        else:
            print(f"⚠ 警告: aa_lcr实体文件不存在: {entities_list_file}")
            print(f"  如果实体已提取，请确保文件路径正确")
    elif chunks:
        build_entities_file_from_dataset(chunks_file, entities_file, dataset_type, max_samples, chunks=chunks)
    else:
        build_entities_file_from_dataset(dataset_path, entities_file, dataset_type, max_samples)
    
    print("\n" + "=" * 80)
    print("✓ 提取完成！")
    print("=" * 80)
    print(f"\n输出文件:")
    print(f"  - 实体关系文件: {entities_file}")
    print(f"  - Chunks文件: {chunks_file}")
    print(f"  - 向量数据库: vec_db_cache/{vec_db_key}.db")
    print(f"\n注意: 此脚本只提取实体和chunks，不构建实体树。")


def main():
    # 在程序开始时检查并显示API key
    check_and_display_api_key()
    
    import argparse
    
    parser = argparse.ArgumentParser(
        description="从数据集提取实体和chunks（不构建实体树）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 提取MedQA数据集（从textbooks目录，不涉及QA数据）
  python extract_entities_and_chunks.py --dataset ./datasets/unified/Med_data_clean/textbooks --dataset-type medqa
  
  # 提取DART数据集
  python extract_entities_and_chunks.py --dataset ./datasets/processed/dart.json --dataset-type dart
  
  # 提取TriviaQA数据集（从wikipedia目录，不涉及QA数据）
  python extract_entities_and_chunks.py --dataset ./datasets/trivial_official/evidence/wikipedia --dataset-type triviaqa
  
  # 提取TriviaQA数据集（也可以传入evidence目录，会自动使用wikipedia子目录）
  python extract_entities_and_chunks.py --dataset ./datasets/trivial_official/evidence --dataset-type triviaqa
  
  # 提取TriviaQA数据集（只执行到步骤1，查看chunks提取效果）
  python extract_entities_and_chunks.py --dataset ./datasets/trivial_official/evidence/wikipedia --dataset-type triviaqa --stop-at 1
  
  # 设置每个abstract对应5个chunks（默认是2）
  python extract_entities_and_chunks.py --dataset ./datasets/unified/Med_data_clean/textbooks --dataset-type medqa --chunks-per-node 5
  
  # TriviaQA：添加文件标记（BEGIN/END OF TXT）
  python extract_entities_and_chunks.py --dataset ./datasets/trivial_official/evidence/wikipedia --dataset-type triviaqa --add-file-markers
  
  # aa_lcr数据集：从已有的chunks和entities文件构建向量数据库（chunks和entities已提取）
  python extract_entities_and_chunks.py --dataset ./extracted_data/aalcr_chunks.json --dataset-type aa_lcr --output-dir ./extracted_data
        """
    )
    
    parser.add_argument('--dataset', type=str, required=True,
                       help='数据集JSON文件路径（对于aa_lcr，可以是chunks JSON文件路径）')
    parser.add_argument('--dataset-type', type=str, 
                       choices=['medqa', 'dart', 'triviaqa', 'aa_lcr', 'auto'],
                       default='auto',
                       help='数据集类型（默认：auto自动检测）')
    parser.add_argument('--output-dir', type=str, default='./extracted_data',
                       help='输出目录（默认：./extracted_data）')
    parser.add_argument('--max-samples', type=int, default=None,
                       help='最大处理样本数（默认：None处理全部）')
    parser.add_argument('--stop-at', type=int, choices=[1, 2, 3, 4], default=None,
                       help='执行到哪一步停止 (1=提取chunks, 2=保存chunks, 3=构建向量数据库, 4=提取实体，默认：执行全部)')
    parser.add_argument('--chunks-per-node', type=int, default=5,
                       help='每个abstract节点对应的chunk数量（默认：2）')
    parser.add_argument('--add-file-markers', action='store_true',
                       help='在TriviaQA chunks中添加BEGIN/END OF TXT标记（默认：False）')
    
    args = parser.parse_args()
    
    extract_and_save(
        dataset_path=args.dataset,
        dataset_type=args.dataset_type,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        stop_at=args.stop_at,
        chunks_per_node=args.chunks_per_node,
        add_file_markers=args.add_file_markers
    )


if __name__ == "__main__":
    main()

