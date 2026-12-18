"""Tree structures used by the legacy entity tree and the abstract bridge.

Legacy entity trees depend on ``pybloom_live``.  Import them lazily so the
Bridge-RAG abstract tree and its tests do not require baseline-only packages.
"""

__all__ = ["EntityNode", "EntityTree"]


def __getattr__(name):
    if name == "EntityNode":
        from trag_tree.node import EntityNode

        return EntityNode
    if name == "EntityTree":
        from trag_tree.tree import EntityTree

        return EntityTree
    raise AttributeError(name)
