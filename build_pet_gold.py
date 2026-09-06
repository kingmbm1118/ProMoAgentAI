#!/usr/bin/env python3
"""Build the PET reference models that `evaluate.py --gold` scores against.

The PET benchmark ships token-level annotations, not diagrams, so the reference
models the conformance scoring needs have to be derived from those annotations.
This script does that derivation and writes one BPMN file per document, which is
what makes the quality column of the evaluation reproducible from published
data alone.

    python build_pet_gold.py --out gold/pet

Source: PET v1.1 (Bellan et al., 2022), relation annotations from
https://github.com/patriziobellan86/PETv1.1. The 45 document names match
`raw/pet/`, so `gold/pet/doc-1.1.bpmn` is the reference for `raw/pet/doc-1.1.txt`.

Construction
------------
Entities come from the IOB2 `ner_tags`; the process graph comes from the `flow`
relations. Activities and XOR/AND gateways become nodes. A Condition
Specification is a branch label rather than a step, so it is spliced out of the
graph and its text is carried on the sequence flow it sat on. Gateway mentions
joined by a `same gateway` relation are merged into one node, since the
annotation splits a single decision across the tokens that express it. Nodes
with no incoming flow get a start event, nodes with no outgoing flow get an end
event.

An activity label is the annotated verb plus the Activity Data it `uses`, so
`sents` becomes `sents dismissal`. That is the closest thing the annotation
offers to the task name a modeler would write, and `evaluate.py` normalizes both
sides before replay rather than requiring the strings to match exactly.

Nothing here is derived from the generated models, so the references are
independent of the system under evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

RELATIONS_URL = ("https://raw.githubusercontent.com/patriziobellan86/PETv1.1/"
                 "master/PETv1.1-relations.json")

NODE_TYPES = {"Activity", "XOR Gateway", "AND Gateway"}
GATEWAY_TYPES = {"XOR Gateway", "AND Gateway"}

Key = Tuple[int, int]          # (sentence id, head word id)


# ---------------------------------------------------------------------------
# Annotation parsing
# ---------------------------------------------------------------------------

def entity_spans(doc: Dict) -> Dict[Key, Dict]:
    """Every annotated entity, keyed by the head token the relations point at."""
    spans: Dict[Key, Dict] = {}
    current: Optional[Dict] = None
    for token, tid, tag, sid in zip(doc["tokens"], doc["tokens-IDs"],
                                    doc["ner_tags"], doc["sentence-IDs"]):
        if tag.startswith("B-"):
            current = {"type": tag[2:], "key": (sid, tid), "tokens": [token]}
            spans[(sid, tid)] = current
        elif tag.startswith("I-") and current is not None:
            current["tokens"].append(token)
        else:
            current = None
    return spans


def text_of(span: Dict) -> str:
    return " ".join(span["tokens"]).strip()


def activity_labels(doc: Dict, spans: Dict[Key, Dict]) -> Dict[Key, str]:
    """Verb plus the Activity Data it uses, which reads like a task name."""
    objects: Dict[Key, List[str]] = {}
    for rel in doc["relations"]:
        if rel["relation-type"] != "uses":
            continue
        src = (rel["source-head-sentence-ID"], rel["source-head-word-ID"])
        tgt = spans.get((rel["target-head-sentence-ID"], rel["target-head-word-ID"]))
        if tgt is not None:
            objects.setdefault(src, []).append(text_of(tgt))

    labels: Dict[Key, str] = {}
    for key, span in spans.items():
        if span["type"] != "Activity":
            continue
        labels[key] = text_of(span)
        obj = objects.get(key, [])
        if obj:
            labels[key] += " (%s)" % obj[0]
    return labels


def merge_gateways(doc: Dict, spans: Dict[Key, Dict]) -> Dict[Key, Key]:
    """Union-find over `same gateway`, so one decision is one node."""
    parent: Dict[Key, Key] = {}

    def find(k: Key) -> Key:
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for rel in doc["relations"]:
        if rel["relation-type"] != "same gateway":
            continue
        a = (rel["source-head-sentence-ID"], rel["source-head-word-ID"])
        b = (rel["target-head-sentence-ID"], rel["target-head-word-ID"])
        if a in spans and b in spans:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    return {k: find(k) for k in list(parent)}


def build_graph(doc: Dict) -> Tuple[Dict[Key, Dict], List[Tuple[Key, Key, str]]]:
    """Nodes and directed edges, with condition specifications spliced out."""
    spans = entity_spans(doc)
    labels = activity_labels(doc, spans)
    canonical = merge_gateways(doc, spans)

    def canon(key: Key) -> Key:
        return canonical.get(key, key)

    raw_edges: List[Tuple[Key, Key]] = []
    for rel in doc["relations"]:
        if rel["relation-type"] != "flow":
            continue
        src = (rel["source-head-sentence-ID"], rel["source-head-word-ID"])
        tgt = (rel["target-head-sentence-ID"], rel["target-head-word-ID"])
        if src in spans and tgt in spans:
            raw_edges.append((src, tgt))

    # A Condition Specification labels a branch. Bridge across it so the branch
    # keeps its condition text without becoming a step in the model.
    conditions = {k for k, s in spans.items() if s["type"] == "Condition Specification"}
    outgoing: Dict[Key, List[Key]] = {}
    for src, tgt in raw_edges:
        outgoing.setdefault(src, []).append(tgt)

    edges: List[Tuple[Key, Key, str]] = []
    for src, tgt in raw_edges:
        if src in conditions:
            continue                                  # emitted from its predecessor
        if tgt in conditions:
            for onward in outgoing.get(tgt, []):
                if onward not in conditions:
                    edges.append((canon(src), canon(onward), text_of(spans[tgt])))
            continue
        edges.append((canon(src), canon(tgt), ""))

    nodes: Dict[Key, Dict] = {}
    for key in {k for e in edges for k in e[:2]}:
        span = spans.get(key)
        if span is None or span["type"] not in NODE_TYPES:
            continue
        nodes[key] = {
            "type": span["type"],
            "label": labels.get(key, text_of(span)),
        }

    edges = [e for e in edges if e[0] in nodes and e[1] in nodes and e[0] != e[1]]
    seen = set()
    unique = []
    for src, tgt, cond in edges:
        if (src, tgt) in seen:
            continue
        seen.add((src, tgt))
        unique.append((src, tgt, cond))
    return add_explicit_joins(nodes, unique)


def add_explicit_joins(nodes: Dict[Key, Dict],
                       edges: List[Tuple[Key, Key, str]]
                       ) -> Tuple[Dict[Key, Dict], List[Tuple[Key, Key, str]]]:
    """Give every implicit merge a gateway of its own.

    An activity with two incoming flows carries implicit join semantics that
    BPMN tools read inconsistently, and a Petri net built from it can require a
    token on each branch, which deadlocks a model whose branches are
    alternatives. The annotation never puts two outgoing flows on an activity,
    so a merge is the only implicit construct present, and an exclusive join is
    what it means: the paths into it are alternatives. Making it explicit also
    matches the deterministic validator, which rejects implicit forks outright.
    """
    indegree: Dict[Key, int] = {k: 0 for k in nodes}
    for _src, tgt, _cond in edges:
        indegree[tgt] += 1

    merges = [k for k, deg in indegree.items()
              if deg > 1 and nodes[k]["type"] not in GATEWAY_TYPES]
    if not merges:
        return nodes, edges

    joins: Dict[Key, Key] = {}
    for i, key in enumerate(merges):
        gate: Key = (-1, -(i + 1))              # synthetic key, outside the text
        nodes[gate] = {"type": "XOR Gateway", "label": ""}
        joins[key] = gate

    rewired: List[Tuple[Key, Key, str]] = []
    for src, tgt, cond in edges:
        rewired.append((src, joins.get(tgt, tgt), cond))
    for key, gate in joins.items():
        rewired.append((gate, key, ""))
    return nodes, rewired


# ---------------------------------------------------------------------------
# BPMN emission
# ---------------------------------------------------------------------------

BPMN_HEADER = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<bpmn:definitions xmlns:bpmn="http://www.omg.org/spec/BPMN/20100524/MODEL" '
    'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
    'id="Definitions_{doc}" targetNamespace="http://bpmn.io/schema/bpmn">\n'
    '  <bpmn:process id="Process_{doc}" isExecutable="false">\n'
)
BPMN_FOOTER = "  </bpmn:process>\n</bpmn:definitions>\n"


def _id(prefix: str, n: int) -> str:
    return "%s_%d" % (prefix, n)


def to_bpmn(doc_name: str, nodes: Dict[Key, Dict],
            edges: List[Tuple[Key, Key, str]]) -> str:
    safe = re.sub(r"[^A-Za-z0-9_]", "_", doc_name)
    ids: Dict[Key, str] = {}
    for i, key in enumerate(nodes):
        kind = nodes[key]["type"]
        prefix = ("Gateway" if kind in GATEWAY_TYPES else "Activity")
        ids[key] = _id(prefix, i)

    indeg = {k: 0 for k in nodes}
    outdeg = {k: 0 for k in nodes}
    for src, tgt, _ in edges:
        outdeg[src] += 1
        indeg[tgt] += 1

    flows: List[Tuple[str, str, str, str]] = []      # id, source, target, name
    for i, (src, tgt, cond) in enumerate(edges):
        flows.append((_id("Flow", i), ids[src], ids[tgt], cond))

    lines: List[str] = []
    starts = [k for k in nodes if indeg[k] == 0]
    ends = [k for k in nodes if outdeg[k] == 0]
    if not starts and nodes:
        # Every node has a predecessor, so the annotated flow closes a cycle with
        # no entry. The process still has to begin somewhere; the node whose head
        # token comes first in the text is where the description starts.
        starts = [min((k for k in nodes if k[0] >= 0), default=next(iter(nodes)))]
    for i, key in enumerate(starts):
        sid = _id("StartEvent", i)
        lines.append('    <bpmn:startEvent id="%s" name="start" />' % sid)
        flows.append((_id("FlowStart", i), sid, ids[key], ""))
    for i, key in enumerate(ends):
        eid = _id("EndEvent", i)
        lines.append('    <bpmn:endEvent id="%s" name="end" />' % eid)
        flows.append((_id("FlowEnd", i), ids[key], eid, ""))

    for key, node in nodes.items():
        name = escape(node["label"])
        if node["type"] == "XOR Gateway":
            lines.append('    <bpmn:exclusiveGateway id="%s" name="%s" />'
                         % (ids[key], name))
        elif node["type"] == "AND Gateway":
            lines.append('    <bpmn:parallelGateway id="%s" name="%s" />'
                         % (ids[key], name))
        else:
            lines.append('    <bpmn:task id="%s" name="%s" />' % (ids[key], name))

    for fid, src, tgt, name in flows:
        attrs = ' name="%s"' % escape(name) if name else ""
        lines.append('    <bpmn:sequenceFlow id="%s" sourceRef="%s" targetRef="%s"%s />'
                     % (fid, src, tgt, attrs))

    return (BPMN_HEADER.format(doc=safe) + "\n".join(lines) + "\n" + BPMN_FOOTER)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def load_relations(cache: str) -> List[Dict]:
    if os.path.exists(cache):
        with open(cache, "r", encoding="utf-8") as fh:
            return json.load(fh)
    print("downloading %s" % RELATIONS_URL)
    with urllib.request.urlopen(RELATIONS_URL, timeout=120) as resp:
        payload = resp.read().decode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
    with open(cache, "w", encoding="utf-8") as fh:
        fh.write(payload)
    return json.loads(payload)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="gold/pet", help="output directory")
    ap.add_argument("--cache", default="gold/PETv1.1-relations.json",
                    help="where the downloaded annotations are kept")
    args = ap.parse_args()

    docs = load_relations(args.cache)
    os.makedirs(args.out, exist_ok=True)

    labels_index: Dict[str, List[str]] = {}
    written = 0
    for doc in docs:
        name = doc["document name"]
        nodes, edges = build_graph(doc)
        if not nodes:
            print("  %-12s no flow annotations, skipped" % name)
            continue
        path = os.path.join(args.out, name + ".bpmn")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(to_bpmn(name, nodes, edges))
        labels_index[name] = [n["label"] for n in nodes.values()
                              if n["type"] == "Activity"]
        written += 1
        acts = len(labels_index[name])
        gates = sum(1 for n in nodes.values() if n["type"] in GATEWAY_TYPES)
        print("  %-12s %2d activities, %2d gateways, %2d flows"
              % (name, acts, gates, len(edges)))

    with open(os.path.join(args.out, "activity_labels.json"), "w",
              encoding="utf-8") as fh:
        json.dump(labels_index, fh, indent=1, ensure_ascii=False)

    print("\nwrote %d reference models to %s" % (written, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
