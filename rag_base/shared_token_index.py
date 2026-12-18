"""Versioned, resumable sidecar derived exclusively from existing source spans."""
import hashlib
import itertools
import json
import sqlite3
import time
import zlib
from pathlib import Path


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_shared_token_index(path, old_path, forest_path, forest, raw_chunks, encoder, *, unit_batch=16, shard_id=0, shard_count=1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    identity = {"encoder": encoder.identity(), "old_context_sha256": file_hash(old_path),
                "forest_sha256": file_hash(forest_path), "unit_batch": unit_batch}
    old = sqlite3.connect(f"file:{Path(old_path).resolve()}?mode=ro", uri=True)
    if old.execute("SELECT value FROM metadata WHERE key='complete'").fetchone() != ("true",):
        raise RuntimeError("Original source-context index is incomplete")
    connection = sqlite3.connect(path,timeout=60)
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS units(source_id TEXT PRIMARY KEY,content_sha256 TEXT NOT NULL,links INTEGER NOT NULL,tokens INTEGER NOT NULL,segments INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS pairs(entity TEXT NOT NULL,node_id INTEGER NOT NULL,ordinal INTEGER NOT NULL,
            source_id TEXT NOT NULL,start INTEGER NOT NULL,end INTEGER NOT NULL,signature INTEGER NOT NULL,importance REAL NOT NULL,
            PRIMARY KEY(entity,node_id,ordinal));
    """)
    saved = connection.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
    encoded_identity = json.dumps(identity, sort_keys=True)
    if saved and saved[0] != encoded_identity:
        raise RuntimeError("Shared-token sidecar identity mismatch")
    connection.execute("INSERT OR IGNORE INTO metadata VALUES('identity',?)", (encoded_identity,))
    total = old.execute("SELECT count(*) FROM pairs").fetchone()[0]
    unit_total = old.execute("SELECT count(distinct source_id) FROM pairs").fetchone()[0]
    complete = connection.execute("SELECT value FROM metadata WHERE key='complete'").fetchone()
    if complete and complete[0] == "true":
        if connection.execute("SELECT count(*) FROM pairs").fetchone()[0] != total:
            raise RuntimeError("Complete token index has wrong link count")
        connection.close(); old.close()
        return {"passed": True, "reused": True, "pairs": total, "units": unit_total, "path": str(path), "identity": identity}
    connection.execute("INSERT OR REPLACE INTO metadata VALUES('complete','false')")
    connection.commit()
    nodes = {node.get_pair_id(): node for tree in forest for node in tree.get_all_nodes().values()}
    done = dict(connection.execute("SELECT source_id,content_sha256 FROM units"))
    cursor = old.execute("""SELECT p.source_id,p.node_id,p.entity,p.ordinal,p.start,p.end,p.importance,c.text
        FROM pairs p JOIN contexts c ON p.context_hash=c.hash ORDER BY p.source_id,p.node_id,p.entity,p.ordinal""")
    batch, processed, started = [], len(done), time.perf_counter()
    def flush():
        nonlocal processed
        if not batch:
            return
        bundles = encoder.encode([unit[1] for unit in batch], required_ranges=[sorted({(row[4],row[5]) for row in unit[2]}) for unit in batch])
        with connection:
            for (source_id, text, rows), bundle in zip(batch, bundles):
                records = [(row[2],row[1],row[3],source_id,row[4],row[5],bundle.signature(row[4],row[5]),row[6]) for row in rows]
                connection.executemany("INSERT OR REPLACE INTO pairs VALUES(?,?,?,?,?,?,?,?)", records)
                connection.execute("INSERT OR REPLACE INTO units VALUES(?,?,?,?,?)", (source_id,hashlib.sha256(text.encode()).hexdigest(),len(rows),len(bundle.offsets),bundle.segments))
        processed += len(batch)
        batch.clear()
        if processed % 256 < unit_batch or processed == unit_total:
            global_done=connection.execute('SELECT count(*) FROM units').fetchone()[0]
            print(json.dumps({"token_index":str(path.parent.name),"worker":shard_id,"units_done":global_done,"units_total":unit_total,"elapsed_seconds":round(time.perf_counter()-started,1)}),flush=True)
    for source_id, group in itertools.groupby(cursor, key=lambda row: row[0]):
        if zlib.crc32(source_id.encode()) % shard_count != shard_id:
            continue
        rows = list(group)
        text = nodes[int(source_id[1:])].get_content() if source_id.startswith("A") else raw_chunks[int(source_id[1:])]
        digest = hashlib.sha256(text.encode()).hexdigest()
        if source_id in done:
            if done[source_id] != digest:
                raise RuntimeError("Checkpoint source text changed")
            continue
        if any(not (0 <= row[4] < row[5] <= len(text)) or text[row[4]:row[5]] != row[7] for row in rows):
            raise RuntimeError(f"Source context offsets mismatch: {source_id}")
        batch.append((source_id,text,rows))
        if len(batch) >= unit_batch:
            flush()
    flush()
    if shard_count>1:
        connection.close();old.close()
        return {'passed':True,'shard_id':shard_id,'shard_count':shard_count,'elapsed_seconds':time.perf_counter()-started}
    if connection.execute("SELECT count(*) FROM pairs").fetchone()[0] != total or connection.execute("SELECT count(*) FROM units").fetchone()[0] != unit_total:
        raise RuntimeError("Shared-token index did not cover all original source links")
    connection.execute("CREATE INDEX IF NOT EXISTS pairs_by_node ON pairs(node_id,entity,ordinal)")
    connection.execute("INSERT OR REPLACE INTO metadata VALUES('complete','true')")
    connection.commit()
    result = {"passed": True,"reused":False,"pairs":total,"units":unit_total,"elapsed_seconds":time.perf_counter()-started,"path":str(path),"identity":identity}
    path.with_suffix(".report.json").write_text(json.dumps(result,indent=2))
    connection.close(); old.close()
    return result


def load_shared_signatures(path, expected_identity):
    with sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro",uri=True) as connection:
        metadata = dict(connection.execute("SELECT key,value FROM metadata"))
        if metadata.get("complete") != "true" or json.loads(metadata["identity"]) != expected_identity:
            raise RuntimeError("Unverified or incompatible shared-token sidecar")
        result = {}
        for node_id,entity,signature in connection.execute("SELECT node_id,entity,signature FROM pairs ORDER BY node_id,entity,ordinal"):
            result.setdefault(node_id,{}).setdefault(entity,[]).append(signature)
    return {node_id:{entity:tuple(values) for entity,values in entities.items()} for node_id,entities in result.items()}
