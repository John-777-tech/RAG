import os
import sys

node_hash = dict()

current_dir = os.path.dirname(os.path.abspath(__file__))
for build_dir in ("build-local", "build"):
    so_path = os.path.join(current_dir, "..", "TRAG-cuckoofilter", build_dir)
    if os.path.isdir(so_path):
        sys.path.insert(0, so_path)

# cuckoo_filter_module只在search_method==7时使用，延迟导入
cuckoo_filter_module = None
try:
    import cuckoo_filter_module
except ImportError:
    # 如果模块未编译，将在使用时报错
    pass

filter = None


def change_filter(max_num_keys):
    global filter
    if cuckoo_filter_module is None:
        raise ImportError("cuckoo_filter_module is required. Please compile TRAG-cuckoofilter first.")
    filter = cuckoo_filter_module.CuckooFilter(max_num_keys=max(1, max_num_keys))


def cuckoo_build(max_num, max_node):
    global filter
    if cuckoo_filter_module is None:
        raise ImportError("cuckoo_filter_module is required. Please compile TRAG-cuckoofilter first.")
    filter.build(max_tree_num=max_num, max_node_num=max_node)


def cuckoo_extract(entity):
    global filter
    if cuckoo_filter_module is None:
        raise ImportError("cuckoo_filter_module is required. Please compile TRAG-cuckoofilter first.")
    
    if filter is None:
        return ""
    item_ = cuckoo_filter_module.EntityStruct()
    item_.content = entity.casefold().strip()
    info = filter.extract(item_)
    return info


def cuckoo_lookup_pair_ids(entity):
    """Look up an entity through the actual Cuckoo buckets.

    Unlike the old direct ``addr_map`` access, this executes fingerprint lookup
    and increments the matched entry's temperature counter as described in the
    paper.
    """

    global filter
    if cuckoo_filter_module is None:
        raise ImportError("cuckoo_filter_module is required. Please compile TRAG-cuckoofilter first.")
    if filter is None:
        return []
    item_ = cuckoo_filter_module.EntityStruct()
    item_.content = entity.casefold().strip()
    return list(filter.lookup_abstract_addresses(item_))


def rebuild_cuckoo_filter(entity_to_pair_ids):
    """Atomically rebuild the table and its address blocks from Python data."""

    global filter
    if cuckoo_filter_module is None:
        raise ImportError("cuckoo_filter_module is required. Please compile TRAG-cuckoofilter first.")
    normalized = {}
    for entity, values in entity_to_pair_ids.items():
        pair_ids = []
        for value in values:
            pair_id = value.get_pair_id() if hasattr(value, "get_pair_id") else int(value)
            if pair_id not in pair_ids:
                pair_ids.append(pair_id)
        if pair_ids:
            normalized[entity.casefold().strip()] = pair_ids
    change_filter(max(1, len(normalized) * 2))
    return cuckoo_filter_module.rebuild_entity_abstract_filter(filter, normalized)


def cuckoo_sort():
    global filter
    if cuckoo_filter_module is None:
        raise ImportError("cuckoo_filter_module is required. Please compile TRAG-cuckoofilter first.")
    filter.sort()
