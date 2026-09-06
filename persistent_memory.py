"""
Persistent Cross-Session Memory for ProMoAgentAI

Generalizes SessionMemory beyond the boundary of a single modeling session.
Completed error-repair episodes are abstracted into reusable *repair patterns*,
stored in a knowledge base that survives session boundaries, and retrieved when
structurally similar failures recur later.

Three components, per the extended paper:

  PatternAbstractor  distills a finished episode into
                     <error signature, context features, repair action, outcome stats>
  KnowledgeBase      SQLite-backed store of repair patterns (one file per tenant)
  PatternRetriever   two-stage lookup: exact match on (category, signature hash),
                     then approximate match ranked by similarity x success rate

Design commitments:
  * Generalization, not recording  - instance IDs, labels and free text are
    stripped at abstraction time, so nothing document-specific is persisted.
  * Relevance-bounded retrieval    - only the top-k patterns above a similarity
    floor are surfaced to an agent.
  * Monotonic safety               - patterns are advisory prompt context, never
    automated transformations. The agent may override any of them.
  * Inspectability                 - everything is human-readable text and can be
    listed, edited or deleted through the admin helpers below.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_DB_PATH = os.environ.get("PROMOAGENT_KB_PATH", "knowledge_base.db")

# Similarity floor for the approximate stage. Below this a pattern is treated as
# unrelated and never reaches the agent prompt (relevance-bounded retrieval).
MIN_SIMILARITY = 0.45
DEFAULT_TOP_K = 3


# --------------------------------------------------------------- taxonomy

STRUCTURAL_MARKERS = (
    "disconnected", "not connected", "dangling", "missing outgoing",
    "missing incoming", "no outgoing", "no incoming", "unreachable",
    "sequenceflow", "sequence flow", "sourceref", "targetref",
    "missing start", "missing end", "no start event", "no end event",
    "duplicate id", "undefined reference", "malformed", "parse error",
    "not well-formed", "xml syntax",
)

DEPLOYMENT_MARKERS = (
    "historytimetolive", "camunda", "deployment", "engine", "deploy",
    "unsupported element", "process definition", "candidate group",
    "assignee", "form key", "executable",
)

SEMANTIC_MARKERS = (
    "missing activity", "missing task", "gateway", "xor", "and gateway",
    "parallel", "exclusive", "condition", "branch", "logic", "ordering",
    "wrong order", "semantic", "does not reflect", "not described",
)


def classify_error(error_message: str) -> str:
    """Map a raw error string onto the three-way taxonomy.

    Deployment is checked first because engine rejections often also mention
    structural vocabulary, and the engine-specific repair is the useful one.
    """
    text = (error_message or "").lower()
    if any(m in text for m in DEPLOYMENT_MARKERS):
        return "deployment"
    if any(m in text for m in STRUCTURAL_MARKERS):
        return "structural"
    if any(m in text for m in SEMANTIC_MARKERS):
        return "semantic"
    return "structural"


# Ordered (subtype, qualifier, pattern) rules used to build a stable signature.
SIGNATURE_RULES: List[Tuple[str, str, str, str]] = [
    ("deployment", "missing-attribute", "historyTimeToLive", r"historytimetolive"),
    ("deployment", "missing-attribute", "assignee", r"\bassignee\b|candidate\s*group"),
    ("deployment", "not-executable", "isExecutable", r"isexecutable|not executable"),
    ("deployment", "unsupported-element", "engine", r"unsupported (element|type)"),
    ("structural", "disconnected-element", "missing-outgoing-flow",
     r"(no|missing) outgoing|dangling"),
    ("structural", "disconnected-element", "missing-incoming-flow",
     r"(no|missing) incoming"),
    ("structural", "disconnected-element", "unreachable-node", r"unreachable|not connected|disconnected"),
    ("structural", "missing-event", "start-event", r"(no|missing) start\s*event"),
    ("structural", "missing-event", "end-event", r"(no|missing) end\s*event"),
    ("structural", "invalid-reference", "dangling-ref", r"sourceref|targetref|undefined reference"),
    ("structural", "duplicate-id", "element-id", r"duplicate id"),
    ("structural", "malformed-xml", "parse-error", r"not well-formed|parse error|xml syntax|malformed"),
    ("semantic", "missing-gateway", "conditional-failure-clause",
     r"(if|when).*(fail|error|reject|unsuccessful)|failure branch"),
    ("semantic", "missing-gateway", "conditional-branch-described",
     r"missing (xor|exclusive)|should be (xor|exclusive)|condition(al)? (branch|gateway)"),
    ("semantic", "missing-gateway", "parallel-branch-described",
     r"missing (and|parallel)|should be (and|parallel)|simultaneous|in parallel|at the same time"),
    ("semantic", "wrong-gateway-type", "xor-vs-and", r"(xor|exclusive).*(and|parallel)|(and|parallel).*(xor|exclusive)"),
    ("semantic", "missing-activity", "activity-omitted", r"missing (activity|task|step)|not represented"),
    ("semantic", "wrong-ordering", "sequence-mismatch", r"wrong order|out of order|incorrect sequence"),
]

_ID_RE = re.compile(r"\b(?:[A-Za-z_][\w-]*_)?(?:0x)?[0-9a-f]{4,}\b", re.I)
_QUOTED_RE = re.compile(r"""(['"`])(?:(?!\1).)*\1""")
_NUM_RE = re.compile(r"\b\d+\b")
_WS_RE = re.compile(r"\s+")


def normalize_error(error_message: str) -> str:
    """Strip instance-specific detail so signatures generalize across documents."""
    text = (error_message or "").lower()
    text = _QUOTED_RE.sub(" <name> ", text)
    text = _ID_RE.sub(" <id> ", text)
    text = re.sub(r"\b(activity|task|gateway|event|flow|process)[_\-]?\w*\d+\w*\b",
                  r" <\1_id> ", text)
    text = _NUM_RE.sub(" <n> ", text)
    text = re.sub(r"[^\w<>/\- ]+", " ", text)
    return _WS_RE.sub(" ", text).strip()


def build_signature(error_message: str, category: Optional[str] = None) -> str:
    """Produce `<category>/<subtype>/<qualifier>` for the given error."""
    category = category or classify_error(error_message)
    text = (error_message or "").lower()
    for cat, subtype, qualifier, pattern in SIGNATURE_RULES:
        if cat != category:
            continue
        if re.search(pattern, text, re.I):
            return "%s/%s/%s" % (cat, subtype, qualifier)
    kernel = "-".join(normalize_error(error_message).split()[:4]) or "unspecified"
    return "%s/general/%s" % (category, kernel)


def signature_hash(signature: str) -> str:
    return hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------- context features


def extract_context_features(bpmn_xml: str = "", description: str = "",
                             language: str = "en") -> Dict[str, Any]:
    """Describe the process at repair time, without retaining its content."""
    xml = bpmn_xml or ""
    n_tasks = len(re.findall(r"<[\w:]*(?:task|Task)\b", xml))
    n_xor = len(re.findall(r"exclusiveGateway", xml))
    n_and = len(re.findall(r"parallelGateway", xml))
    n_flows = len(re.findall(r"sequenceFlow", xml))

    if n_tasks <= 5:
        band = "small"
    elif n_tasks <= 12:
        band = "medium"
    elif n_tasks <= 20:
        band = "large"
    else:
        band = "very-large"

    desc = (description or "").lower()
    return {
        "size_band": band,
        "activity_count": n_tasks,
        "has_parallelism": bool(n_and) or any(
            k in desc for k in ("simultaneous", "in parallel", "at the same time",
                                "meanwhile", "in the meantime")),
        "has_branching": bool(n_xor) or any(
            k in desc for k in (" if ", "otherwise", "either", " or ")),
        "has_loop": any(k in desc for k in ("repeat", "each item", "for each",
                                            "until", "loop", "again")),
        "flow_count": n_flows,
        "language": language or "en",
    }


def context_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    """Agreement between two context-feature maps, in [0, 1]."""
    if not a or not b:
        return 0.5
    keys = ("size_band", "has_parallelism", "has_branching", "has_loop", "language")
    hits = sum(1 for k in keys if a.get(k) == b.get(k))
    return hits / float(len(keys))


# --------------------------------------------------------------- patterns


@dataclass
class RepairPattern:
    """<error signature, context features, repair action, outcome statistics>"""

    error_category: str
    error_signature: str
    repair_action: str
    context_features: Dict[str, Any] = field(default_factory=dict)
    success_count: int = 0
    failure_count: int = 0
    pattern_id: Optional[int] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

    @property
    def applications(self) -> int:
        return self.success_count + self.failure_count

    @property
    def success_rate(self) -> float:
        """Laplace-smoothed, so a single lucky hit does not outrank a proven one."""
        return (self.success_count + 1.0) / (self.applications + 2.0)

    def to_prompt_line(self) -> str:
        return (
            "- [%s] %s\n  Suggested repair: %s\n  Track record: succeeded %d time(s), "
            "failed %d time(s)."
            % (self.error_category, self.error_signature, self.repair_action,
               self.success_count, self.failure_count)
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["success_rate"] = round(self.success_rate, 3)
        d["applications"] = self.applications
        return d


class PatternAbstractor:
    """Turns completed error-repair episodes into reusable repair patterns."""

    MAX_ACTION_CHARS = 400

    def abstract(self, error_message: str, fix_description: str,
                 bpmn_xml: str = "", description: str = "",
                 language: str = "en") -> Optional[RepairPattern]:
        if not error_message or not fix_description:
            return None

        category = classify_error(error_message)
        signature = build_signature(error_message, category)
        action = self._generalize_action(fix_description)
        if not action:
            return None

        return RepairPattern(
            error_category=category,
            error_signature=signature,
            repair_action=action,
            context_features=extract_context_features(bpmn_xml, description, language),
        )

    def _generalize_action(self, fix_description: str) -> str:
        """Strip instance identifiers and labels from the recorded fix."""
        text = _QUOTED_RE.sub("the referenced element", fix_description or "")
        text = _ID_RE.sub("the element", text)
        text = re.sub(r"\b(Activity|Task|Gateway|Event|Flow|Process)_\w+\b",
                      "the element", text)
        text = _WS_RE.sub(" ", text).strip()
        if len(text) > self.MAX_ACTION_CHARS:
            text = text[: self.MAX_ACTION_CHARS].rsplit(" ", 1)[0] + "..."
        return text


# ----------------------------------------------------------- knowledge base


class KnowledgeBase:
    """SQLite-backed store of repair patterns, shared across sessions.

    One file per tenant keeps a deployment self-contained and makes the
    privacy boundary explicit: a consultancy can hold one database per client.
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS repair_patterns (
        pattern_id      INTEGER PRIMARY KEY AUTOINCREMENT,
        error_category  TEXT NOT NULL,
        error_signature TEXT NOT NULL,
        signature_hash  TEXT NOT NULL,
        context_features TEXT NOT NULL DEFAULT '{}',
        repair_action   TEXT NOT NULL,
        success_count   INTEGER NOT NULL DEFAULT 0,
        failure_count   INTEGER NOT NULL DEFAULT 0,
        created_at      TEXT NOT NULL,
        updated_at      TEXT NOT NULL,
        UNIQUE (signature_hash, repair_action)
    );
    CREATE INDEX IF NOT EXISTS idx_category ON repair_patterns (error_category);
    CREATE INDEX IF NOT EXISTS idx_sighash  ON repair_patterns (signature_hash);
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        self._lock = threading.Lock()
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(self.SCHEMA)

    # -- writes ----------------------------------------------------------

    def upsert(self, pattern: RepairPattern) -> int:
        """Insert a pattern, or merge it into an identical existing one."""
        now = datetime.now().isoformat(timespec="seconds")
        sh = signature_hash(pattern.error_signature)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT pattern_id, success_count, failure_count FROM repair_patterns "
                "WHERE signature_hash = ? AND repair_action = ?",
                (sh, pattern.repair_action),
            ).fetchone()
            if row:
                conn.execute(
                    "UPDATE repair_patterns SET success_count = ?, failure_count = ?, "
                    "context_features = ?, updated_at = ? WHERE pattern_id = ?",
                    (row["success_count"] + pattern.success_count,
                     row["failure_count"] + pattern.failure_count,
                     json.dumps(pattern.context_features), now, row["pattern_id"]),
                )
                return int(row["pattern_id"])
            cur = conn.execute(
                "INSERT INTO repair_patterns (error_category, error_signature, "
                "signature_hash, context_features, repair_action, success_count, "
                "failure_count, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (pattern.error_category, pattern.error_signature, sh,
                 json.dumps(pattern.context_features), pattern.repair_action,
                 pattern.success_count, pattern.failure_count, now, now),
            )
            return int(cur.lastrowid)

    def record_outcome(self, pattern_id: int, success: bool) -> None:
        """Update a pattern's track record after the agent applied or rejected it."""
        col = "success_count" if success else "failure_count"
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE repair_patterns SET %s = %s + 1, updated_at = ? "
                "WHERE pattern_id = ?" % (col, col), (now, pattern_id))

    # -- reads -----------------------------------------------------------

    def _row_to_pattern(self, row: sqlite3.Row) -> RepairPattern:
        try:
            ctx = json.loads(row["context_features"])
        except (ValueError, TypeError):
            ctx = {}
        return RepairPattern(
            pattern_id=row["pattern_id"],
            error_category=row["error_category"],
            error_signature=row["error_signature"],
            repair_action=row["repair_action"],
            context_features=ctx,
            success_count=row["success_count"],
            failure_count=row["failure_count"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def find_exact(self, signature: str) -> List[RepairPattern]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM repair_patterns WHERE signature_hash = ?",
                (signature_hash(signature),)).fetchall()
        return [self._row_to_pattern(r) for r in rows]

    def find_by_category(self, category: str) -> List[RepairPattern]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM repair_patterns WHERE error_category = ?",
                (category,)).fetchall()
        return [self._row_to_pattern(r) for r in rows]

    def all_patterns(self) -> List[RepairPattern]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM repair_patterns ORDER BY pattern_id").fetchall()
        return [self._row_to_pattern(r) for r in rows]

    # -- administration (inspectability) ---------------------------------

    def delete(self, pattern_id: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM repair_patterns WHERE pattern_id = ?",
                         (pattern_id,))

    def update_action(self, pattern_id: int, repair_action: str) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE repair_patterns SET repair_action = ?, updated_at = ? "
                         "WHERE pattern_id = ?", (repair_action, now, pattern_id))

    def clear(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM repair_patterns")

    def stats(self) -> Dict[str, Any]:
        patterns = self.all_patterns()
        by_cat: Dict[str, int] = {}
        for p in patterns:
            by_cat[p.error_category] = by_cat.get(p.error_category, 0) + 1
        applied = [p for p in patterns if p.applications]
        mean_sr = (sum(p.success_count for p in applied) /
                   float(sum(p.applications for p in applied))) if applied else 0.0
        total = float(len(patterns)) or 1.0
        return {
            "total_patterns": len(patterns),
            "by_category": by_cat,
            "by_category_pct": {k: round(100.0 * v / total, 1) for k, v in by_cat.items()},
            "total_applications": sum(p.applications for p in patterns),
            "mean_success_rate": round(mean_sr, 3),
            "db_path": self.db_path,
        }


# -------------------------------------------------------------- retrieval


def _token_set(text: str) -> set:
    return set(re.split(r"[^\w]+", (text or "").lower())) - {""}


def lexical_similarity(a: str, b: str) -> float:
    """Jaccard over signature tokens. Deterministic and dependency-free."""
    ta, tb = _token_set(a.replace("/", " ")), _token_set(b.replace("/", " "))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


class _EmbeddingIndex:
    """Sentence-embedding stage, served by a FAISS inner-product index.

    Signatures are encoded once with a sentence-transformer and cached, then
    searched through `faiss.IndexFlatIP`. Vectors are L2-normalised on encode, so
    inner product is cosine similarity and the FAISS result is exact rather than
    approximate: the index buys speed as the knowledge base grows, not a
    different ranking.

    Both libraries are optional. If either is missing the retriever falls back to
    `lexical_similarity`, which keeps the module runnable with no extra
    dependencies. `backend` reports which path actually served a query, so an
    evaluation run can record it instead of guessing.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.available = False
        self.backend = "lexical"
        self._model = None
        self._model_name = model_name
        self._faiss = None
        self._cache: Dict[str, Any] = {}

    def _ensure(self) -> bool:
        if self._model is not None:
            return self.available
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
            self.available = True
            self.backend = "embedding"
        except Exception:
            self._model = False
            self.available = False
            return False
        try:
            import faiss
            self._faiss = faiss
            self.backend = "faiss"
        except Exception:
            self._faiss = None      # embeddings without FAISS: plain dot product
        return self.available

    def _encode(self, texts: List[str]):
        """Encode with a per-signature cache, so repeat lookups cost nothing."""
        import numpy as np
        missing = [t for t in texts if t not in self._cache]
        if missing:
            vecs = self._model.encode(missing, normalize_embeddings=True)
            for text, vec in zip(missing, np.asarray(vecs, dtype="float32")):
                self._cache[text] = vec
        return np.stack([self._cache[t] for t in texts]).astype("float32")

    def similarity(self, query: str, candidates: List[str]) -> Optional[List[float]]:
        if not self._ensure() or not candidates:
            return None
        try:
            import numpy as np
            mat = self._encode(candidates)
            q = self._encode([query])
            if self._faiss is not None:
                index = self._faiss.IndexFlatIP(mat.shape[1])
                index.add(mat)
                scores, ids = index.search(q, len(candidates))
                out = [0.0] * len(candidates)
                for score, idx in zip(scores[0], ids[0]):
                    if idx >= 0:
                        out[int(idx)] = float(score)
                return out
            return (mat @ q[0]).tolist()
        except Exception:
            return None


class PatternRetriever:
    """Two-stage retrieval: exact signature hash, then approximate match.

    Candidates are ranked by similarity weighted by the pattern's historical
    success rate, so a repair that keeps working outranks a near-miss that does
    not. Anything below MIN_SIMILARITY never reaches the prompt.
    """

    def __init__(self, kb: KnowledgeBase, use_embeddings: bool = True):
        self.kb = kb
        self._index = _EmbeddingIndex() if use_embeddings else None

    @property
    def backend(self) -> str:
        """Which similarity stage is live: 'faiss', 'embedding' or 'lexical'.

        Reported by the evaluation harness so a run records the retrieval path it
        actually used rather than the one that was installed.
        """
        if self._index is None:
            return "lexical"
        self._index._ensure()
        return self._index.backend

    def retrieve(self, error_message: str, bpmn_xml: str = "",
                 description: str = "", language: str = "en",
                 top_k: int = DEFAULT_TOP_K) -> List[Tuple[RepairPattern, float]]:
        category = classify_error(error_message)
        signature = build_signature(error_message, category)
        ctx = extract_context_features(bpmn_xml, description, language)

        exact = self.kb.find_exact(signature)
        scored: List[Tuple[RepairPattern, float]] = [
            (p, 1.0 * p.success_rate * (0.5 + 0.5 * context_similarity(ctx, p.context_features)))
            for p in exact
        ]

        seen = {(p.pattern_id) for p, _ in scored}
        candidates = [p for p in self.kb.find_by_category(category)
                      if p.pattern_id not in seen]
        if candidates:
            sims = None
            if self._index is not None:
                sims = self._index.similarity(
                    signature, [p.error_signature for p in candidates])
            if sims is None:
                sims = [lexical_similarity(signature, p.error_signature)
                        for p in candidates]
            for p, sim in zip(candidates, sims):
                if sim < MIN_SIMILARITY:
                    continue
                weight = p.success_rate * (0.5 + 0.5 * context_similarity(ctx, p.context_features))
                scored.append((p, float(sim) * weight))

        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:top_k]

    def retrieve_for_generation(self, description: str, language: str = "en",
                                top_k: int = DEFAULT_TOP_K
                                ) -> List[Tuple[RepairPattern, float]]:
        """Preventive path: offer patterns whose context matches the input text.

        Knowledge earned during repair is fed to the Generator before the first
        validation, so recurring mistakes are avoided rather than fixed.
        """
        ctx = extract_context_features("", description, language)
        scored = []
        for p in self.kb.all_patterns():
            if p.applications == 0:
                continue
            csim = context_similarity(ctx, p.context_features)
            if csim < 0.6:
                continue
            scored.append((p, csim * p.success_rate))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:top_k]


# ------------------------------------------------------------- facade


class PersistentMemory:
    """Facade wiring abstractor, knowledge base and retriever together.

    The orchestrator holds one of these for the lifetime of a deployment, while
    SessionMemory is recreated per task.
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH, enabled: bool = True,
                 use_embeddings: bool = True):
        self.enabled = enabled
        self.kb = KnowledgeBase(db_path) if enabled else None
        self.abstractor = PatternAbstractor()
        self.retriever = PatternRetriever(self.kb, use_embeddings) if enabled else None
        # pattern_id -> whether the agent kept the advice, resolved at session end
        self._offered: Dict[int, bool] = {}
        self.applied_count = 0
        self.overridden_count = 0

    # -- retrieval -------------------------------------------------------

    def advice_for_repair(self, error_message: str, bpmn_xml: str = "",
                          description: str = "", language: str = "en") -> str:
        """Prompt fragment for the Fixer/Improver. Empty string when nothing fits."""
        if not self.enabled:
            return ""
        hits = self.retriever.retrieve(error_message, bpmn_xml, description, language)
        if not hits:
            return ""
        for p, _ in hits:
            self._offered.setdefault(p.pattern_id, False)
        lines = ["Repair patterns from earlier sessions with a similar failure.",
                 "These are advisory: apply one only if it fits this model, and "
                 "ignore them otherwise.", ""]
        lines += [p.to_prompt_line() for p, _ in hits]
        return "\n".join(lines)

    def advice_for_generation(self, description: str, language: str = "en") -> str:
        """Prompt fragment for the Generator, applied before the first validation."""
        if not self.enabled:
            return ""
        hits = self.retriever.retrieve_for_generation(description, language)
        if not hits:
            return ""
        lines = ["Modeling hints learned from earlier sessions on similar processes:", ""]
        lines += ["- %s (worked %d/%d times)"
                  % (p.repair_action, p.success_count, max(p.applications, 1))
                  for p, _ in hits]
        return "\n".join(lines)

    # -- feedback --------------------------------------------------------

    def note_pattern_used(self, pattern_id: int, applied: bool) -> None:
        """Record whether the agent took a retrieved pattern's advice.

        Uptake and usefulness are different measurements and are kept apart.
        This one answers "did the Fixer follow the advice", which is what the
        evaluation reports as patterns applied versus overridden. Whether the
        advice repaired the model is settled later by `record_pattern_outcome`,
        once the next validation has run.
        """
        if not self.enabled:
            return
        self._offered[pattern_id] = applied
        if applied:
            self.applied_count += 1
        else:
            self.overridden_count += 1

    def record_pattern_outcome(self, pattern_id: int, resolved: bool) -> None:
        """Credit or debit a pattern by what happened to the error it addressed.

        A pattern earns standing when the failure it was retrieved for is gone
        from the next validation, and loses standing when the failure survives.
        Ranking therefore follows repair effectiveness rather than agent
        compliance, which is what lets a pattern that stops working fall out of
        contention.
        """
        if not self.enabled:
            return
        self.kb.record_outcome(pattern_id, resolved)

    # -- abstraction -----------------------------------------------------

    def learn_from_session(self, session_memory: Any) -> List[int]:
        """Distil a finished session's repair episodes into patterns.

        Called at session end. An episode counts as successful when the session
        ended with a valid model and the attempt was the last one taken for that
        error, which is the signal the knowledge base accumulates.
        """
        if not self.enabled or session_memory is None:
            return []

        attempts = getattr(session_memory, "fix_attempts", []) or []
        if not attempts:
            return []

        session_succeeded = bool(getattr(session_memory, "is_valid_bpmn", False))
        description = getattr(session_memory, "original_description", "") or ""
        language = getattr(session_memory, "detected_language", "en") or "en"
        final_xml = getattr(session_memory, "current_bpmn_xml", "") or ""

        ids: List[int] = []
        for i, attempt in enumerate(attempts):
            is_last = (i == len(attempts) - 1)
            succeeded = bool(getattr(attempt, "success", False)) or (
                is_last and session_succeeded)
            pattern = self.abstractor.abstract(
                error_message=getattr(attempt, "error_message", ""),
                fix_description=getattr(attempt, "fix_description", ""),
                bpmn_xml=final_xml,
                description=description,
                language=language,
            )
            if pattern is None:
                continue
            pattern.success_count = 1 if succeeded else 0
            pattern.failure_count = 0 if succeeded else 1
            ids.append(self.kb.upsert(pattern))
        return ids

    # -- reporting -------------------------------------------------------

    def session_stats(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "patterns_offered": len(self._offered),
            "patterns_applied": self.applied_count,
            "patterns_overridden": self.overridden_count,
            "retrieval_backend": self.retriever.backend,
        }

    def reset_session_counters(self) -> None:
        self._offered = {}
        self.applied_count = 0
        self.overridden_count = 0

    def stats(self) -> Dict[str, Any]:
        if not self.enabled:
            return {"enabled": False}
        out = self.kb.stats()
        out.update(self.session_stats())
        return out
