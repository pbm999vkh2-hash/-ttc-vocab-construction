from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from .metrics import normalize_terms


@dataclass
class TermNode:
    term: str
    start: int
    end: int
    children: list["TermNode"] = field(default_factory=list)
    parent: str | None = None

    @property
    def span(self) -> tuple[int, int]:
        return self.start, self.end


@dataclass
class TermForest:
    sentence_id: int
    sentence: str
    nodes: dict[str, TermNode]
    roots: list[str]
    overlap_edges: list[tuple[str, str]]


def locate_term(sentence: str, term: str) -> tuple[int, int] | None:
    start = sentence.find(term)
    if start < 0:
        return None
    return start, start + len(term)


def contains(outer: TermNode, inner: TermNode) -> bool:
    return outer.start <= inner.start and inner.end <= outer.end and outer.term != inner.term


def overlaps(left: TermNode, right: TermNode) -> bool:
    if contains(left, right) or contains(right, left):
        return False
    return max(left.start, right.start) < min(left.end, right.end)


def build_term_forest(sentence_id: int, sentence: str, candidates: list[str]) -> TermForest:
    nodes: dict[str, TermNode] = {}
    for term in normalize_terms(candidates):
        span = locate_term(sentence, term)
        if not span:
            continue
        nodes[term] = TermNode(term=term, start=span[0], end=span[1])

    for node in sorted(nodes.values(), key=lambda item: (item.end - item.start, item.start)):
        containers = [candidate for candidate in nodes.values() if contains(candidate, node)]
        if not containers:
            continue
        parent = min(containers, key=lambda item: (item.end - item.start, item.start, item.term))
        node.parent = parent.term
        parent.children.append(node)

    for node in nodes.values():
        node.children.sort(key=lambda item: (item.start, item.end - item.start, item.term))

    roots = sorted(
        [node.term for node in nodes.values() if node.parent is None],
        key=lambda term: (nodes[term].start, nodes[term].end - nodes[term].start, term),
    )

    overlap_edges: list[tuple[str, str]] = []
    terms = list(nodes)
    for idx, left_term in enumerate(terms):
        for right_term in terms[idx + 1 :]:
            left = nodes[left_term]
            right = nodes[right_term]
            if left.parent == right.parent and overlaps(left, right):
                overlap_edges.append(tuple(sorted((left_term, right_term))))

    return TermForest(
        sentence_id=sentence_id,
        sentence=sentence,
        nodes=nodes,
        roots=roots,
        overlap_edges=sorted(set(overlap_edges)),
    )


def bfs_terms(forest: TermForest) -> list[str]:
    order: list[str] = []
    queue: deque[str] = deque(forest.roots)
    while queue:
        level_size = len(queue)
        level_terms = [queue.popleft() for _ in range(level_size)]
        order.extend(level_terms)
        for term in level_terms:
            queue.extend(child.term for child in forest.nodes[term].children)
    return order


def tree_edges(forest: TermForest) -> list[dict[str, str]]:
    edges: list[dict[str, str]] = []
    for node in forest.nodes.values():
        for child in node.children:
            edges.append({"source": node.term, "target": child.term, "relation": "contains"})
    for left, right in forest.overlap_edges:
        edges.append({"source": left, "target": right, "relation": "overlaps"})
    return sorted(edges, key=lambda edge: (edge["source"], edge["target"], edge["relation"]))


def conflict_groups(forest: TermForest) -> list[dict[str, Any]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for node in forest.nodes.values():
        for child in node.children:
            adjacency[node.term].add(child.term)
            adjacency[child.term].add(node.term)
    for left, right in forest.overlap_edges:
        adjacency[left].add(right)
        adjacency[right].add(left)

    seen: set[str] = set()
    groups: list[dict[str, Any]] = []
    for term in bfs_terms(forest):
        if term in seen:
            continue
        component: list[str] = []
        queue = deque([term])
        seen.add(term)
        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in sorted(adjacency.get(current, ())):
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        if len(component) > 1:
            component = sorted(
                component,
                key=lambda item: (forest.nodes[item].start, -(forest.nodes[item].end - forest.nodes[item].start), item),
            )
            groups.append(
                {
                    "group_id": f"{forest.sentence_id}:{len(groups)}",
                    "candidates": component,
                    "edges": [
                        edge
                        for edge in tree_edges(forest)
                        if edge["source"] in component and edge["target"] in component
                    ],
                }
            )
    return groups


def serialize_forest(forest: TermForest) -> dict[str, Any]:
    levels: list[list[str]] = []
    queue: deque[str] = deque(forest.roots)
    while queue:
        level_size = len(queue)
        level_terms = [queue.popleft() for _ in range(level_size)]
        levels.append(level_terms)
        for term in level_terms:
            queue.extend(child.term for child in forest.nodes[term].children)
    return {
        "sentence_id": forest.sentence_id,
        "sentence": forest.sentence,
        "bfs_levels": levels,
        "nodes": [
            {
                "term": node.term,
                "start": node.start,
                "end": node.end,
                "parent": node.parent,
                "children": [child.term for child in node.children],
            }
            for node in sorted(forest.nodes.values(), key=lambda item: (item.start, item.end, item.term))
        ],
        "edges": tree_edges(forest),
        "conflict_groups": conflict_groups(forest),
    }
