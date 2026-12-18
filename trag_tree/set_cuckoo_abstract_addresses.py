"""
设置Cuckoo Filter中Entity的Abstract地址

在Python层面调用C++函数，将Abstract的pair_id存储到Cuckoo Filter的EntityAddr中
"""
from trag_tree import hash as cuckoo_hash

cuckoo_filter_module = cuckoo_hash.cuckoo_filter_module
if cuckoo_filter_module is None:
    print("Warning: cuckoo_filter_module not available. Please compile TRAG-cuckoofilter first.")


def set_entity_abstract_addresses_in_cuckoo(entity_name: str, abstract_pair_ids: list):
    """
    设置Entity在Cuckoo Filter中对应的Abstract地址（pair_ids）
    
    Args:
        entity_name: 实体名称
        abstract_pair_ids: Abstract的pair_id列表
    """
    if cuckoo_filter_module is None:
        print(f"Warning: Cannot set abstract addresses for entity '{entity_name}' - cuckoo_filter_module not available")
        return False
    
    try:
        cuckoo_filter_module.set_entity_abstract_addresses(entity_name, abstract_pair_ids)
        return True
    except Exception as e:
        print(f"Error setting abstract addresses for entity '{entity_name}': {e}")
        return False


def get_entity_abstract_addresses_from_cuckoo(entity_name: str) -> list:
    """
    从Cuckoo Filter获取Entity对应的Abstract地址（pair_ids）
    
    Args:
        entity_name: 实体名称
        
    Returns:
        list of pair_ids
    """
    if cuckoo_filter_module is None:
        return []
    
    try:
        return cuckoo_hash.cuckoo_lookup_pair_ids(entity_name)
    except Exception as e:
        print(f"Error getting abstract addresses for entity '{entity_name}': {e}")
        return []


def update_cuckoo_filter_with_abstract_addresses(
    entity_to_abstract_map: dict
):
    """
    批量更新Cuckoo Filter中的Entity到Abstract地址映射
    
    Args:
        entity_to_abstract_map: dict, {entity: [AbstractNode, ...]}
    """
    if cuckoo_filter_module is None:
        raise RuntimeError(
            "cuckoo_filter_module is unavailable; compile TRAG-cuckoofilter before using search_method=7"
        )
    
    print("正在重建Cuckoo Filter及Abstract地址映射...")
    count = cuckoo_hash.rebuild_cuckoo_filter(entity_to_abstract_map)
    print(f"✓ 已将 {count} 个entities插入Cuckoo Filter")
    return count



