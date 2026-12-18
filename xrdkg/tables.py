"""Flatten JSON-LD knowledge graphs into node, edge, and literal Parquet tables.

Preserves the exact IRIs from the JSON-LD graph so tabular ML workflows can consume
the causal structure without loading an RDF triple store.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import pyarrow as pa
import pyarrow.parquet as pq


def kg_tables(kg: Dict[str, Any]):
    """Walk one JSON-LD graph and split it into (nodes, edges, literals) row lists."""
    pattern = kg["@id"]
    nodes, edges, lits = [], [], []

    def walk(obj, parent=None, pred=None):
        if isinstance(obj, list):
            for o in obj:
                walk(o, parent, pred)
            return
        if not isinstance(obj, dict):
            if parent is not None:
                lits.append((pattern, parent, pred, json.dumps(obj) if not isinstance(obj, str) else obj))
            return
        oid = obj.get("@id")
        if oid is None:                        # anonymous structured value: serialize as JSON literal
            if parent is not None:
                lits.append((pattern, parent, pred, json.dumps(obj, default=str)))
            return
        if parent is not None:
            edges.append((pattern, parent, pred, oid))
        typ = obj.get("@type")
        if typ is not None:
            for t in (typ if isinstance(typ, list) else [typ]):
                nodes.append((pattern, oid, t))
        for k, v in obj.items():
            if k.startswith("@"):
                continue
            walk(v, oid, k)

    walk({k: v for k, v in kg.items() if k != "@context"})
    return nodes, edges, lits


def write_tables(all_tables: List, prefix: str):
    """Concatenate per-pattern tables and write `{prefix}_nodes.parquet`,
    `{prefix}_edges.parquet`, and `{prefix}_literals.parquet`."""
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    cols = {"nodes": ["pattern", "id", "type"], "edges": ["pattern", "subject", "predicate", "object"],
            "literals": ["pattern", "subject", "predicate", "value"]}
    for i, name in enumerate(("nodes", "edges", "literals")):
        rows = [r for t in all_tables for r in t[i]]
        tbl = pa.table({c: [r[j] for r in rows] for j, c in enumerate(cols[name])})
        pq.write_table(tbl, f"{prefix}_{name}.parquet")
