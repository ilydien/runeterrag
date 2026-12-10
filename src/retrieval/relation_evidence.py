"""Ambil evidence relasi aktual untuk kartu yang sudah diretrieve.

Modul ini hanya membaca edge yang sudah ada di graph. Ia tidak mengubah
Cypher, ranking, candidate pool, atau memakai qrels. Direct edge diberi label
sebagai evidence retrieval; path dua hop hanya disertakan bila benar-benar
ditemukan di graph.
"""

from __future__ import annotations

from typing import Any

from src.common import config

MAX_RELATION_EVIDENCE = 80


def _node_payload(node: Any) -> dict[str, Any]:
    data = dict(node)
    return {
        "cardCode": data.get("cardCode"),
        "name": data.get("name"),
    }


def _edge_payload(edge: Any) -> dict[str, Any]:
    props = dict(edge)
    return {
        "type": edge.type,
        "role": props.get("role"),
        "properties": props,
    }


def _query_direct(driver: Any, codes: list[str]) -> list[dict[str, Any]]:
    cypher = """
    MATCH (s:Card)-[r:ASSOCIATED_WITH|REFERENCES]->(t:Card)
    WHERE s.cardCode IN $codes AND t.cardCode IN $codes
    RETURN s, r, t
    LIMIT $limit
    """
    with driver.session(database=config.NEO4J_DATABASE) as session:
        records = session.run(
            cypher, codes=codes, limit=MAX_RELATION_EVIDENCE
        )
        return [
            {
                "source": _node_payload(record["s"]),
                "target": _node_payload(record["t"]),
                **_edge_payload(record["r"]),
                "direction": "source_to_target",
                "path": [
                    record["s"].get("cardCode"),
                    record["t"].get("cardCode"),
                ],
            }
            for record in records
        ]


def _query_two_hop(driver: Any, codes: list[str]) -> list[dict[str, Any]]:
    cypher = """
    MATCH p=(s:Card)-[:ASSOCIATED_WITH|REFERENCES*2]->(t:Card)
    WHERE s.cardCode IN $codes AND t.cardCode IN $codes
      AND all(n IN nodes(p) WHERE n.cardCode IN $codes)
    RETURN p
    LIMIT $limit
    """
    with driver.session(database=config.NEO4J_DATABASE) as session:
        records = session.run(
            cypher, codes=codes, limit=MAX_RELATION_EVIDENCE
        )
        rows: list[dict[str, Any]] = []
        for record in records:
            path = record["p"]
            nodes = [_node_payload(node) for node in path.nodes]
            edges = [_edge_payload(edge) for edge in path.relationships]
            if not nodes or not edges:
                continue
            rows.append(
                {
                    "source": nodes[0],
                    "target": nodes[-1],
                    "type": "PATH",
                    "role": None,
                    "properties": {},
                    "direction": "source_to_target",
                    "path": [node.get("cardCode") for node in nodes],
                    "edges": [
                        {
                            **edge,
                            "source": nodes[index],
                            "target": nodes[index + 1],
                        }
                        for index, edge in enumerate(edges)
                    ],
                }
            )
        return rows


def collect_relation_evidence(
    driver: Any,
    card_codes: list[str],
    *,
    include_two_hop: bool = True,
) -> list[dict[str, Any]]:
    """Return deduplicated direct edges dan path dua hop antar final cards."""
    codes = list(dict.fromkeys(str(code) for code in card_codes if code))
    if len(codes) < 2:
        return []
    rows = _query_direct(driver, codes)
    if include_two_hop:
        rows.extend(_query_two_hop(driver, codes))
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        source = (row.get("source") or {}).get("cardCode")
        target = (row.get("target") or {}).get("cardCode")
        path = tuple(row.get("path") or [])
        key = (source, target, row.get("type"), row.get("role"), path)
        unique.setdefault(key, row)
    return list(unique.values())[:MAX_RELATION_EVIDENCE]
