"""
Weighted hybrid ensemble over the three LLM backbones.

The single-model path picks one of Sonnet 4.5, GPT-5.2 or Gemini 3 and lives with
whatever it produces. This module runs all the backbones that have credentials,
scores every candidate against the same structural criteria the validator uses,
and selects by a weighted combination of three signals:

    combined = quality ** Q_EXP  *  weight ** W_EXP  *  (1 + AGREE_BONUS * agreement)

  quality    intrinsic checks on the candidate BPMN (parses, references resolve,
             everything reachable, no implicit forks, diagram present)
  weight     a per-backbone prior, seeded from the per-model figures in the paper
             and then adapted from observed quality as the system runs
  agreement  how closely this candidate matches what the other backbones produced
             for the same description

Agreement matters because the three priors are close together (0.97 / 0.95 / 0.94),
so on their own they barely discriminate. Quality does most of the work, the prior
breaks near-ties, and agreement rewards a candidate that two independent backbones
converged on.

Falls back to plain single-model generation when only one backbone is configured,
so nothing breaks without all three API keys.
"""

from __future__ import annotations

import json
import os
import re
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from config import Config

try:
    from validation import validate_bpmn_comprehensive
except Exception:            # validation is optional at import time
    validate_bpmn_comprehensive = None

M = "{http://www.omg.org/spec/BPMN/20100524/MODEL}"

Q_EXP = 1.0            # exponent on intrinsic quality
W_EXP = 2.0            # exponent on the backbone prior; >1 sharpens near-equal priors
AGREE_BONUS = 0.15     # at most a 15% lift for full agreement with the other backbones
EMA_ALPHA = 0.2        # how fast adapted weights track observed quality
MIN_WEIGHT = 0.05      # a backbone never falls out of the ensemble entirely

WEIGHTS_FILE = os.getenv(
    "ENSEMBLE_WEIGHTS_FILE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ensemble_weights.json"),
)

FLOW_NODE_TAGS = {
    "startEvent", "endEvent", "intermediateCatchEvent", "intermediateThrowEvent",
    "boundaryEvent", "task", "userTask", "serviceTask", "manualTask", "sendTask",
    "receiveTask", "scriptTask", "businessRuleTask", "subProcess", "callActivity",
    "exclusiveGateway", "parallelGateway", "inclusiveGateway", "eventBasedGateway",
    "complexGateway",
}
GATEWAY_TAGS = {"exclusiveGateway", "parallelGateway", "inclusiveGateway",
                "eventBasedGateway", "complexGateway"}
ACTIVITY_TAGS = {"task", "userTask", "serviceTask", "manualTask", "sendTask",
                 "receiveTask", "scriptTask", "businessRuleTask", "subProcess",
                 "callActivity"}
EVENT_TAGS = {"startEvent", "endEvent", "intermediateCatchEvent",
              "intermediateThrowEvent", "boundaryEvent"}


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", (text or "").lower()).strip()


# ---------------------------------------------------------------------------
# Candidate scoring
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    model_name: str
    bpmn_xml: str
    quality: float = 0.0
    agreement: float = 0.0
    weight: float = 0.0
    combined: float = 0.0
    detail: Dict = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.quality > 0.0


def score_quality(bpmn_xml: str) -> (float, Dict):
    """Intrinsic quality of one candidate, in [0, 1], with a per-check breakdown.

    Deliberately the same criteria the reference-model validator applies, so a
    candidate is judged by the standard the corpus itself had to meet.
    """
    detail: Dict[str, float] = {}

    if not bpmn_xml or not bpmn_xml.strip():
        return 0.0, {"parses": 0.0}

    try:
        root = ET.fromstring(bpmn_xml)
    except ET.ParseError as e:
        return 0.0, {"parses": 0.0, "error": str(e)}
    detail["parses"] = 1.0

    proc = root.find(".//" + M + "process")
    if proc is None:
        return 0.05, detail | {"has_process": 0.0}
    detail["has_process"] = 1.0

    nodes, flows = {}, {}
    for el in proc.iter():
        t = _local(el.tag)
        if t in FLOW_NODE_TAGS and el.get("id"):
            nodes[el.get("id")] = t
        elif t == "sequenceFlow" and el.get("id"):
            flows[el.get("id")] = (el.get("sourceRef"), el.get("targetRef"))

    if not nodes:
        return 0.1, detail | {"has_nodes": 0.0}
    detail["has_nodes"] = 1.0
    detail["n_nodes"] = len(nodes)
    detail["n_flows"] = len(flows)

    # references resolve
    bad = sum(1 for s, t in flows.values() if s not in nodes or t not in nodes)
    detail["refs_resolve"] = 1.0 - (bad / len(flows)) if flows else 0.0

    # start and end events present
    starts = [i for i, t in nodes.items() if t == "startEvent"]
    ends = [i for i, t in nodes.items() if t == "endEvent"]
    detail["has_start"] = 1.0 if len(starts) == 1 else (0.5 if starts else 0.0)
    detail["has_end"] = 1.0 if ends else 0.0

    # reachability from a start event
    out_of: Dict[str, List[str]] = {}
    in_of: Dict[str, List[str]] = {}
    for s, t in flows.values():
        out_of.setdefault(s, []).append(t)
        in_of.setdefault(t, []).append(s)

    def _reach(seeds, adj):
        seen, stack = set(), list(seeds)
        while stack:
            cur = stack.pop()
            if cur in seen or cur not in nodes:
                continue
            seen.add(cur)
            stack.extend(adj.get(cur, []))
        return seen

    fwd = _reach(starts, out_of)
    bwd = _reach(ends, in_of)
    detail["reachable"] = len(fwd) / len(nodes)
    detail["co_reachable"] = len(bwd) / len(nodes)

    # no implicit forks: a non-gateway with more than one outgoing flow
    forks = sum(1 for i, t in nodes.items()
                if t not in GATEWAY_TAGS and t != "boundaryEvent"
                and len(out_of.get(i, [])) > 1)
    detail["no_implicit_forks"] = 1.0 - min(forks / len(nodes), 1.0)

    # no parallel gateway that is both a join and a split
    dead = sum(1 for i, t in nodes.items()
               if t == "parallelGateway"
               and len(in_of.get(i, [])) > 1 and len(out_of.get(i, [])) > 1)
    detail["no_deadlock_gateway"] = 0.0 if dead else 1.0

    # exclusive splits should carry guards
    guarded_ok, splits = 0, 0
    for el in proc.iter():
        if _local(el.tag) != "exclusiveGateway":
            continue
        outs = [o.text.strip() for o in el.findall(M + "outgoing") if o.text]
        if len(outs) < 2:
            continue
        splits += 1
        n_guards = 0
        for f in proc.iter(M + "sequenceFlow"):
            if f.get("id") in outs and f.find(M + "conditionExpression") is not None:
                n_guards += 1
        if n_guards >= len(outs) - 1:
            guarded_ok += 1
    detail["guards"] = (guarded_ok / splits) if splits else 1.0

    # diagram interchange present and covering the model
    shapes = {e.get("bpmnElement") for e in root.iter()
              if _local(e.tag) == "BPMNShape"}
    edges = {e.get("bpmnElement") for e in root.iter()
             if _local(e.tag) == "BPMNEdge"}
    detail["di_shapes"] = len(shapes & set(nodes)) / len(nodes)
    detail["di_edges"] = (len(edges & set(flows)) / len(flows)) if flows else 0.0

    # the project's own validator, when importable
    if validate_bpmn_comprehensive is not None:
        try:
            res = validate_bpmn_comprehensive(bpmn_xml)
            n_err = len(res.get("errors", []))
            detail["validator"] = 1.0 / (1.0 + n_err)
        except Exception:
            detail["validator"] = 0.5
    else:
        detail["validator"] = 0.5

    weights = {
        "refs_resolve": 3.0, "has_start": 1.0, "has_end": 1.0,
        "reachable": 3.0, "co_reachable": 2.0,
        "no_implicit_forks": 2.0, "no_deadlock_gateway": 2.0,
        "guards": 1.0, "di_shapes": 1.5, "di_edges": 1.5,
        "validator": 3.0,
    }
    total = sum(weights.values())
    quality = sum(weights[k] * detail.get(k, 0.0) for k in weights) / total
    detail["quality"] = round(quality, 4)
    return quality, detail


def structural_signature(bpmn_xml: str) -> Dict:
    """Normalised activity labels plus the gateway and event mix.

    Only activity labels go into the label set. Event names are excluded because
    almost every model calls its endpoints something like "Start" and "Done", and
    counting those made two entirely unrelated processes look one-third alike.
    """
    try:
        root = ET.fromstring(bpmn_xml)
    except ET.ParseError:
        return {"acts": set(), "gws": {}}
    acts, gws = set(), {}
    for el in root.iter():
        t = _local(el.tag)
        if t in ACTIVITY_TAGS:
            if el.get("name"):
                acts.add(_norm(el.get("name")))
        elif t in GATEWAY_TAGS or t in EVENT_TAGS:
            gws[t] = gws.get(t, 0) + 1
    return {"acts": acts, "gws": gws}


def agreement_score(sig, others) -> float:
    """Mean similarity of one candidate's structure to the other candidates'."""
    if not others:
        return 0.0
    scores = []
    for o in others:
        a, b = sig["acts"], o["acts"]
        jac = len(a & b) / len(a | b) if (a or b) else 0.0
        keys = set(sig["gws"]) | set(o["gws"])
        if keys:
            num = sum(min(sig["gws"].get(k, 0), o["gws"].get(k, 0)) for k in keys)
            den = sum(max(sig["gws"].get(k, 0), o["gws"].get(k, 0)) for k in keys)
            gw = num / den if den else 1.0
        else:
            gw = 1.0
        scores.append(0.7 * jac + 0.3 * gw)
    return sum(scores) / len(scores)


# ---------------------------------------------------------------------------
# Adaptive weights
# ---------------------------------------------------------------------------

class WeightStore:
    """Per-backbone weights, seeded from the paper and adapted from observed quality.

    Persisted as a small JSON file so the priors survive across sessions, in the
    same spirit as the repair patterns in persistent_memory.
    """

    def __init__(self, path: str = WEIGHTS_FILE):
        self.path = path
        self._lock = threading.Lock()
        self.weights: Dict[str, float] = {}
        self.counts: Dict[str, int] = {}
        self._load()

    def _seed(self) -> Dict[str, float]:
        return {name: cfg.get("paper_score", 0.9)
                for name, cfg in Config.MODEL_CONFIGS.items()}

    def _load(self):
        seed = self._seed()
        if os.path.exists(self.path):
            try:
                with open(self.path) as fh:
                    blob = json.load(fh)
                self.weights = {k: float(v) for k, v in blob.get("weights", {}).items()}
                self.counts = {k: int(v) for k, v in blob.get("counts", {}).items()}
            except Exception:
                self.weights, self.counts = {}, {}
        for k, v in seed.items():
            self.weights.setdefault(k, v)
            self.counts.setdefault(k, 0)

    def save(self):
        try:
            with open(self.path, "w") as fh:
                json.dump({"weights": self.weights, "counts": self.counts}, fh, indent=2)
        except OSError:
            pass          # a read-only checkout should not break generation

    def get(self, name: str) -> float:
        return max(self.weights.get(name, 0.9), MIN_WEIGHT)

    def normalised(self, names: List[str]) -> Dict[str, float]:
        raw = {n: self.get(n) for n in names}
        total = sum(raw.values()) or 1.0
        return {n: v / total for n, v in raw.items()}

    def update(self, name: str, observed_quality: float):
        """Exponential moving average towards the quality this backbone delivered."""
        with self._lock:
            cur = self.get(name)
            self.weights[name] = max(
                MIN_WEIGHT, (1 - EMA_ALPHA) * cur + EMA_ALPHA * observed_quality)
            self.counts[name] = self.counts.get(name, 0) + 1
        self.save()


# ---------------------------------------------------------------------------
# The ensemble
# ---------------------------------------------------------------------------

@dataclass
class HybridResult:
    bpmn_xml: str
    winner: str
    candidates: List[Candidate]
    log: List[str] = field(default_factory=list)

    @property
    def used_ensemble(self) -> bool:
        return len([c for c in self.candidates if c.ok]) > 1


class WeightedHybridGenerator:
    """Runs every configured backbone and selects by weighted score."""

    def __init__(self, weight_store: Optional[WeightStore] = None,
                 backbones: Optional[List[str]] = None,
                 adapt: bool = True):
        self.weights = weight_store or WeightStore()
        self.adapt = adapt
        self.backbones = backbones or self._available()

    @staticmethod
    def _available() -> List[str]:
        names = [m["name"] for m in Config.get_all_available_models()]
        configured = os.getenv("ENSEMBLE_BACKBONES", "").strip()
        if configured:
            wanted = [x.strip() for x in configured.split(",") if x.strip()]
            names = [n for n in names if n in wanted]
        return names

    def generate(self, description: str,
                 generate_fn: Callable[[str, str], str],
                 timeout: int = 300) -> HybridResult:
        """generate_fn(model_name, description) must return BPMN XML as a string."""
        log: List[str] = []

        if not self.backbones:
            raise RuntimeError(
                "No LLM backbone has credentials configured. Set at least one of "
                "OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY.")

        if len(self.backbones) == 1:
            only = self.backbones[0]
            log.append(f"Only {only} is configured; running single-model.")
            xml = generate_fn(only, description)
            q, detail = score_quality(xml)
            cand = Candidate(only, xml, quality=q, weight=1.0, combined=q, detail=detail)
            if self.adapt:
                self.weights.update(only, q)
            return HybridResult(xml, only, [cand], log)

        # --- run every backbone concurrently ------------------------------
        candidates: List[Candidate] = []
        with ThreadPoolExecutor(max_workers=len(self.backbones)) as pool:
            futures = {pool.submit(generate_fn, name, description): name
                       for name in self.backbones}
            for fut in as_completed(futures, timeout=timeout):
                name = futures[fut]
                try:
                    xml = fut.result()
                    q, detail = score_quality(xml)
                    candidates.append(Candidate(name, xml, quality=q, detail=detail))
                    log.append(f"{name}: quality {q:.3f} "
                               f"({detail.get('n_nodes', 0)} nodes, "
                               f"{detail.get('n_flows', 0)} flows)")
                except Exception as e:
                    candidates.append(Candidate(name, "", error=str(e)))
                    log.append(f"{name}: failed ({type(e).__name__}: {e})")

        usable = [c for c in candidates if c.ok]
        if not usable:
            raise RuntimeError("Every backbone failed to produce usable BPMN: "
                               + "; ".join(f"{c.model_name}={c.error}" for c in candidates))

        # --- agreement between candidates ---------------------------------
        sigs = {c.model_name: structural_signature(c.bpmn_xml) for c in usable}
        for c in usable:
            others = [sigs[o.model_name] for o in usable if o is not c]
            c.agreement = agreement_score(sigs[c.model_name], others)

        # --- weighted combination ------------------------------------------
        norm = self.weights.normalised([c.model_name for c in usable])
        for c in usable:
            c.weight = norm[c.model_name]
            c.combined = ((c.quality ** Q_EXP)
                          * (c.weight ** W_EXP)
                          * (1.0 + AGREE_BONUS * c.agreement))

        usable.sort(key=lambda c: c.combined, reverse=True)
        best = usable[0]

        for c in usable:
            log.append(f"{c.model_name}: quality {c.quality:.3f} "
                       f"x weight {c.weight:.3f} x agreement {c.agreement:.3f} "
                       f"-> {c.combined:.4f}")
        log.append(f"Selected {best.model_name}.")

        if self.adapt:
            for c in usable:
                self.weights.update(c.model_name, c.quality)
            for c in candidates:
                if not c.ok:
                    self.weights.update(c.model_name, 0.0)

        return HybridResult(best.bpmn_xml, best.model_name, candidates + [], log)


def ensemble_enabled() -> bool:
    """Ensemble is on when asked for and more than one backbone has a key."""
    flag = os.getenv("ENSEMBLE_ENABLED", str(getattr(Config, "ENSEMBLE_ENABLED", False)))
    if str(flag).lower() not in ("1", "true", "yes", "on"):
        return False
    return len(WeightedHybridGenerator._available()) > 1
