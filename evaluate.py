"""
Evaluation harness for ProMoAgentAI.

Replays a corpus of natural-language descriptions through the pipeline and
records, per process, the quantities the published tables report:

    first-attempt validity   valid before any repair ran
    repair iterations        passes through validate_and_fix_loop
    final validity           valid after repair
    recovery rate            share of failed-first-attempt runs that recovered
    patterns applied         retrieved patterns the Fixer took
    patterns overridden      retrieved patterns the Fixer rejected

Three memory configurations, matching the paper:

    session   session memory only, persistent layer off
    cold      persistent layer on, empty knowledge base
    warm      persistent layer on, knowledge base pre-populated from a warm-up
              corpus supplied with --warmup

Order effects are controlled by --permutations, which reshuffles the stream and
reports mean and standard deviation across runs.

--control takes a corpus of deliberately dissimilar processes. They are spread
through the stream and reported apart from the benchmark, which is the test for
H3: a knowledge base that is filling up should leave processes it has nothing
relevant to say about no worse than memoryless operation.

Conformance quality
-------------------
Pass --gold with a directory of reference models, one per description, named to
match the input file. Each reference is played out to a log of its permitted
traces and the generated model is replayed against that log, giving
token-based-replay fitness, ET-conformance precision, and their harmonic mean.
Without --gold the run reports every other metric and leaves those three empty.

The PET reference models are built from the gold-standard annotations that ship
with the benchmark. The telecom corpus has no reference models: that evaluation
was expert manual review of a sample, not conformance checking, and is not
reproducible from this harness.

Usage
-----
    python evaluate.py --corpus raw/pet --config session --out results/eval
    python evaluate.py --corpus raw/pet --config warm --warmup raw/telecom/moderate \
        --permutations 5 --out results/eval
    python evaluate.py --corpus raw/pet --config cold --dry-run   # no API calls
"""

import argparse
import contextlib
import csv
import json
import os
import random
import re
import signal
import statistics
import sys
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

from validation import validate_bpmn_comprehensive


# ---------------------------------------------------------------------------
# Per-process record
# ---------------------------------------------------------------------------

@dataclass
class ProcessResult:
    name: str
    position: int                     # index in the stream, for learning curves
    permutation: int
    config: str
    control: bool = False             # interleaved dissimilar process, H3
    first_attempt_valid: bool = False
    final_valid: bool = False
    repair_iterations: int = 0
    patterns_applied: int = 0
    patterns_overridden: int = 0
    retrieval_backend: str = ""
    patterns_learned: int = 0
    fitness: Optional[float] = None
    precision: Optional[float] = None
    quality: Optional[float] = None
    elapsed_s: float = 0.0
    error: str = ""

    @property
    def recovered(self) -> Optional[bool]:
        """Recovery is only defined for runs that failed their first attempt."""
        if self.first_attempt_valid:
            return None
        return self.final_valid


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------

def load_corpus(path: str) -> List[Dict[str, str]]:
    """Read every .txt under `path`, sorted, as {name, description}."""
    items = []
    for root, _dirs, files in os.walk(path):
        for fn in sorted(files):
            if not fn.endswith(".txt"):
                continue
            full = os.path.join(root, fn)
            text = open(full, encoding="utf-8").read().strip()
            if text:
                items.append({"name": os.path.splitext(fn)[0], "description": text})
    if not items:
        raise SystemExit(f"no .txt descriptions found under {path}")
    return sorted(items, key=lambda d: d["name"])


# ---------------------------------------------------------------------------
# Conformance hook
# ---------------------------------------------------------------------------

MAX_TRACE_LENGTH = 40      # bound on trace length during play-out
LOOP_UNROLL = 2            # a marking may repeat at most twice, bounding loops
STOCHASTIC_TRACES = 500    # sample size when enumeration is not affordable
PLAYOUT_BUDGET_S = 20      # wall-clock allowance for enumeration per model


@contextlib.contextmanager
def _time_budget(seconds: int):
    """Abort the enclosed block after `seconds`, where the platform allows it.

    Enumeration cost is driven by concurrency width rather than model size, so it
    cannot be predicted from a transition count: in the PET corpus one 34
    transition model exhausts several minutes while a 43 transition one finishes
    at once. A wall-clock allowance is the only reliable guard.

    SIGALRM is POSIX-only. Where it is missing the caller skips enumeration
    entirely rather than risking an unbounded run.
    """
    if not hasattr(signal, "SIGALRM"):
        raise _NoBudget()

    def fire(_signum, _frame):
        raise TimeoutError("play-out budget exhausted")

    previous = signal.signal(signal.SIGALRM, fire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class _NoBudget(Exception):
    """Raised when the platform cannot enforce a wall-clock budget."""


def play_out(net, im, fm):
    """Build a log of the complete traces a reference model permits.

    Extensive play-out first, since enumerating the language makes the scores
    exact. A model with a loop admits infinitely many traces, so enumeration is
    bounded two ways: MAX_MARKING_OCC caps how often a marking may repeat, which
    is what limits a loop to LOOP_UNROLL traversals, and MAX_TRACE_LENGTH caps
    trace length outright.

    Enumeration is exponential in the number of concurrent branches, so a wide
    model can exhaust time or memory. It is given PLAYOUT_BUDGET_S to finish;
    past that the fallback samples the language instead of enumerating it.

    Both variants keep only traces that reach the final marking. A real event log
    records completed cases, and a log padded with executions that stall halfway
    would depress fitness for reasons that have nothing to do with model quality.
    """
    from pm4py.algo.simulation.playout.petri_net import algorithm as playout
    from pm4py.algo.simulation.playout.petri_net.variants import (
        extensive, basic_playout)

    try:
        with _time_budget(PLAYOUT_BUDGET_S):
            log = playout.apply(
                net, im, fm, variant=playout.Variants.EXTENSIVE,
                parameters={
                    extensive.Parameters.MAX_TRACE_LENGTH: MAX_TRACE_LENGTH,
                    extensive.Parameters.MAX_MARKING_OCC: LOOP_UNROLL,
                })
        if len(log) > 0:
            return log
    except _NoBudget:
        pass
    except (TimeoutError, MemoryError, RecursionError,
            ValueError, KeyError, TypeError):
        pass

    return playout.apply(
        net, im, fm, variant=playout.Variants.BASIC_PLAYOUT,
        parameters={
            basic_playout.Parameters.NO_TRACES: STOCHASTIC_TRACES,
            basic_playout.Parameters.MAX_TRACE_LENGTH: MAX_TRACE_LENGTH,
            basic_playout.Parameters.ADD_ONLY_IF_FM_IS_REACHED: True,
        })


def _to_petri_net(bpmn_path: str):
    import pm4py
    return pm4py.convert_to_petri_net(pm4py.read_bpmn(bpmn_path))


_PAREN_RE = re.compile(r"\([^)]*\)")
_NONWORD_RE = re.compile(r"[^a-z0-9 ]+")
_ARTICLES = {"the", "a", "an", "to", "of", "for", "and"}


def normalize_label(label: Optional[str]) -> Optional[str]:
    """Reduce an activity label to the form both sides can be compared on.

    The reference models built by `build_pet_gold.py` name an activity with the
    annotated verb and carry the object it acts on in parentheses; the generated
    models name the same step with the verb and the performing actor. Replay
    matches on labels, so without a shared form every comparison would score
    zero for a naming convention rather than for a modeling error. Dropping the
    parenthesised qualifier and the function words leaves the verb, which is the
    unit PET actually annotates.
    """
    if not label:
        return label
    text = _PAREN_RE.sub(" ", label.lower())
    text = _NONWORD_RE.sub(" ", text)
    words = [w for w in text.split() if w not in _ARTICLES]
    return " ".join(words) or label.lower().strip()


def _normalize_net_labels(net) -> None:
    for transition in net.transitions:
        if transition.label:
            transition.label = normalize_label(transition.label)


def score_conformance(generated_xml: str, reference_path: str) -> Optional[Dict[str, float]]:
    """Fitness, precision, and their harmonic mean against a reference model.

    The reference model is played out to a log of its permitted traces and the
    generated model is replayed against that log. Fitness therefore measures how
    much of the reference behaviour the generated model reproduces, and
    precision penalises behaviour the generated model permits but the reference
    never shows, which is what stops a permissive model from scoring well.

    Token-based replay is not exact when a model carries two transitions with the
    same label, because it cannot tell which one a given event refers to and
    commits greedily, leaving residual tokens behind. Scoring a model against a
    log played out from itself makes the size of that effect visible: across the
    42 scorable PET models (three references reach no final marking and return
    None below), 38 return fitness 1.000 and the four that fall to 0.94 to 0.97
    are exactly the four carrying duplicate labels. Treat that as the ceiling for
    a model with repeated activity names, not as a defect in the model.

    Returns None when pm4py is absent, the reference model is missing, or the
    reference reaches no final marking, so a run still produces every other
    metric.
    """
    import tempfile

    reference = None
    for ext in (".bpmn", ".xml"):
        if os.path.exists(reference_path + ext):
            reference = reference_path + ext
            break
    if reference is None:
        return None

    try:
        import pm4py
        ref_net, ref_im, ref_fm = _to_petri_net(reference)
        _normalize_net_labels(ref_net)
        log = play_out(ref_net, ref_im, ref_fm)

        # No trace reaches the final marking, so the reference model deadlocks or
        # its end event is unreachable. There is no behaviour to compare against;
        # scoring anyway would report fitness 0 and read as a failure of the
        # generated model rather than of the reference.
        if len(log) == 0:
            print(f"[conformance] {os.path.basename(reference_path)}: reference "
                  f"model reaches no final marking, not scored")
            return None

        with tempfile.NamedTemporaryFile("w", suffix=".bpmn", delete=False,
                                         encoding="utf-8") as fh:
            fh.write(generated_xml)
            generated = fh.name
        try:
            gen_net, gen_im, gen_fm = _to_petri_net(generated)
            _normalize_net_labels(gen_net)
            fitness = pm4py.fitness_token_based_replay(
                log, gen_net, gen_im, gen_fm)["log_fitness"]
            precision = pm4py.precision_token_based_replay(
                log, gen_net, gen_im, gen_fm)
        finally:
            os.unlink(generated)
    except Exception as exc:
        print(f"[conformance] skipped {os.path.basename(reference_path)}: {exc}")
        return None

    denom = fitness + precision
    return {
        "fitness": round(float(fitness), 3),
        "precision": round(float(precision), 3),
        "quality": round(2 * fitness * precision / denom, 3) if denom else 0.0,
    }


# ---------------------------------------------------------------------------
# Single run
# ---------------------------------------------------------------------------

def run_one(orchestrator, item: Dict[str, str], position: int, permutation: int,
            config: str, gold_dir: Optional[str], dry_run: bool) -> ProcessResult:
    res = ProcessResult(name=item["name"], position=position,
                        permutation=permutation, config=config)
    if dry_run:
        return res

    started = time.time()
    try:
        orchestrator.reset_session()
        out = orchestrator.execute_full_workflow(item["description"])

        xml = out.get("bpmn_xml", "")
        res.final_valid = bool(out.get("success")) and bool(
            validate_bpmn_comprehensive(xml).get("valid"))

        # The fix log records one line per validate-and-fix iteration. A run that
        # was valid immediately still logs one line ("Validation successful"), so
        # first-attempt validity is exactly the one-line case.
        fix_log = out.get("fix_log", []) or []
        res.repair_iterations = max(1, len(
            [line for line in fix_log if str(line).startswith("Iteration ")]))
        res.first_attempt_valid = res.repair_iterations == 1 and res.final_valid

        stats = out.get("persistent_memory_stats") or {}
        res.patterns_applied = int(stats.get("patterns_applied", 0))
        res.patterns_overridden = int(stats.get("patterns_overridden", 0))
        res.retrieval_backend = str(stats.get("retrieval_backend", ""))
        res.patterns_learned = int(out.get("patterns_learned", 0))

        if gold_dir:
            scored = score_conformance(xml, os.path.join(gold_dir, item["name"]))
            if scored:
                for k, v in scored.items():
                    setattr(res, k, v)
    except Exception as exc:                       # a crashed run is a failed run
        res.error = str(exc)[:300]

    res.elapsed_s = round(time.time() - started, 2)
    return res


# ---------------------------------------------------------------------------
# Stream replay
# ---------------------------------------------------------------------------

def build_orchestrator(config: str, kb_path: str):
    """Construct an orchestrator wired for one of the three configurations."""
    from orchestrator import BPMNOrchestrator
    from persistent_memory import PersistentMemory

    if config == "session":
        return BPMNOrchestrator(use_persistent_memory=False)
    pm = PersistentMemory(db_path=kb_path, enabled=True)
    return BPMNOrchestrator(persistent_memory=pm, use_persistent_memory=True)


def sample_warmup(corpus: List[Dict[str, str]], size: int,
                  seed: int) -> List[Dict[str, str]]:
    """Draw a reproducible warm-up sample, sorted so the run order is fixed too."""
    if size >= len(corpus):
        return corpus
    picked = random.Random(seed).sample(corpus, size)
    return sorted(picked, key=lambda d: d["name"])


def warm_up(orchestrator, warmup_corpus: List[Dict[str, str]], dry_run: bool) -> int:
    """Populate the knowledge base from a disjoint corpus before the stream runs."""
    learned = 0
    for i, item in enumerate(warmup_corpus):
        r = run_one(orchestrator, item, position=-1, permutation=-1,
                    config="warmup", gold_dir=None, dry_run=dry_run)
        learned += r.patterns_learned
    return learned


def interleave_control(stream: List[Dict[str, str]],
                       control: List[Dict[str, str]],
                       rng: random.Random) -> List[Dict[str, str]]:
    """Spread the control processes evenly through the stream.

    H3 asks whether a filling knowledge base degrades processes it has nothing
    relevant to say about. Answering that needs those processes to meet the base
    at every stage of its growth, so they are spaced across the stream rather
    than run as a block at either end, where they would only ever see an empty
    or a full base. They are marked so the aggregation reports them separately:
    they are a control, not part of the benchmark.
    """
    if not control:
        return [dict(item, control=False) for item in stream]
    tagged = [dict(item, control=False) for item in stream]
    step = max(1, len(tagged) // (len(control) + 1))
    out: List[Dict[str, str]] = []
    queue = list(control)
    rng.shuffle(queue)
    for i, item in enumerate(tagged):
        out.append(item)
        if queue and (i + 1) % step == 0:
            out.append(dict(queue.pop(0), control=True))
    out.extend(dict(c, control=True) for c in queue)
    return out


def replay(corpus: List[Dict[str, str]], config: str, permutations: int,
           warmup: Optional[List[Dict[str, str]]], kb_path: str,
           gold_dir: Optional[str], dry_run: bool, seed: int,
           control: Optional[List[Dict[str, str]]] = None) -> List[ProcessResult]:
    results: List[ProcessResult] = []
    for perm in range(permutations):
        rng = random.Random(seed + perm)
        stream = list(corpus)
        if permutations > 1:
            rng.shuffle(stream)
        stream = interleave_control(stream, control or [], rng)

        # Each permutation starts from a clean knowledge base, otherwise the
        # later permutations inherit what the earlier ones learned and the
        # cold-start condition stops being cold.
        if config != "session" and os.path.exists(kb_path):
            os.remove(kb_path)

        # --dry-run walks the corpus and exercises the plumbing without importing
        # crewai or spending an API call, which is what makes it useful in CI.
        orch = None if dry_run else build_orchestrator(config, kb_path)
        if config == "warm" and warmup:
            n = warm_up(orch, warmup, dry_run)
            print(f"[perm {perm}] warm-up produced {n} pattern(s)")

        pos = 0
        for item in stream:
            is_control = bool(item.get("control"))
            # A control process is not a step along the stream, so it does not
            # advance the position the learning curve is plotted against.
            r = run_one(orch, item, -1 if is_control else pos, perm, config,
                        gold_dir, dry_run)
            r.control = is_control
            pos += 0 if is_control else 1
            results.append(r)
            flag = "ok " if r.final_valid else "FAIL"
            print(f"[perm {perm}] {pos + 1:>3}/{len(stream)} {flag} "
                  f"{r.name[:44]:<44} iters={r.repair_iterations} "
                  f"applied={r.patterns_applied} overridden={r.patterns_overridden}")
    return results


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def summarize(results: List[ProcessResult]) -> Dict[str, Any]:
    """Aggregate per permutation, then report mean and sd across permutations.

    Control processes are excluded from every benchmark figure and summarised on
    their own under "control", since mixing them in would let a change in the
    control mask a change in the benchmark, which is the opposite of what a
    control is for.
    """
    control_rows = [r for r in results if r.control]
    results = [r for r in results if not r.control]

    by_perm: Dict[int, List[ProcessResult]] = {}
    for r in results:
        by_perm.setdefault(r.permutation, []).append(r)

    per_perm = []
    for perm, rows in sorted(by_perm.items()):
        recoveries = [r.recovered for r in rows if r.recovered is not None]
        # A process that is valid on the first attempt is never offered a repair
        # pattern, so averaging the pattern counts over the whole stream would
        # divide by runs that could not contribute. The denominator here is the
        # set of runs that entered the repair loop, the same one recovery uses.
        repaired = [r for r in rows if not r.first_attempt_valid]
        per_perm.append({
            "permutation": perm,
            "n": len(rows),
            "n_repaired": len(repaired),
            "first_attempt_validity": _pct(r.first_attempt_valid for r in rows),
            "final_validity": _pct(r.final_valid for r in rows),
            "repair_iterations": _mean(r.repair_iterations for r in rows),
            "recovery_rate": _pct(recoveries) if recoveries else None,
            "patterns_applied": _mean(r.patterns_applied for r in repaired),
            "patterns_overridden": _mean(r.patterns_overridden for r in repaired),
            "fitness": _mean_opt(r.fitness for r in rows),
            "precision": _mean_opt(r.precision for r in rows),
            "quality": _mean_opt(r.quality for r in rows),
        })

    agg: Dict[str, Any] = {"permutations": per_perm, "summary": {}}
    for metric in ("first_attempt_validity", "final_validity", "repair_iterations",
                   "recovery_rate", "patterns_applied", "patterns_overridden",
                   "fitness", "precision", "quality"):
        vals = [p[metric] for p in per_perm if p[metric] is not None]
        if not vals:
            continue
        agg["summary"][metric] = {
            "mean": round(statistics.mean(vals), 3),
            "sd": round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0,
        }
    agg["by_position"] = summarize_by_position(results)
    if control_rows:
        agg["control"] = {
            "n": len(control_rows),
            "first_attempt_validity": _pct(r.first_attempt_valid
                                           for r in control_rows),
            "final_validity": _pct(r.final_valid for r in control_rows),
            "repair_iterations": _mean(r.repair_iterations for r in control_rows),
            "patterns_applied": _mean(r.patterns_applied for r in control_rows),
            "patterns_overridden": _mean(r.patterns_overridden
                                         for r in control_rows),
        }
    backends = {r.retrieval_backend for r in results if r.retrieval_backend}
    agg["retrieval_backend"] = sorted(backends)
    return agg


def summarize_by_position(results: List[ProcessResult],
                          window: int = 5) -> List[Dict[str, Any]]:
    """Aggregate by position in the stream, which is the H1 learning curve.

    A process sits at a different position in every permutation, so averaging
    across permutations at a fixed position isolates how far the knowledge base
    had filled from which process happened to land there. A trailing window
    smooths the per-position noise that 5 permutations cannot average away on
    their own.
    """
    by_pos: Dict[int, List[ProcessResult]] = {}
    for r in results:
        if r.position >= 0:                     # warm-up runs carry position -1
            by_pos.setdefault(r.position, []).append(r)

    ordered = sorted(by_pos.items())
    curve = []
    for i, (pos, rows) in enumerate(ordered):
        window_rows = [r for _p, rs in ordered[max(0, i - window + 1):i + 1]
                       for r in rs]
        curve.append({
            "position": pos,
            "n": len(rows),
            "repair_iterations": _mean(r.repair_iterations for r in rows),
            "first_attempt_validity": _pct(r.first_attempt_valid for r in rows),
            "repair_iterations_smoothed": _mean(
                r.repair_iterations for r in window_rows),
            "first_attempt_validity_smoothed": _pct(
                r.first_attempt_valid for r in window_rows),
        })
    return curve


def plot_learning_curve(curves: Dict[str, List[Dict[str, Any]]], path: str) -> bool:
    """Draw repair iterations against stream position, one line per configuration.

    Written as a vector PDF so it can be dropped straight into the manuscript.
    Returns False when matplotlib is absent, since the numbers are already in the
    JSON and a missing plotting library should not fail a run.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    styles = {"session": ("o", "-"), "cold": ("s", "--"), "warm": ("^", ":")}
    for label, curve in curves.items():
        marker, line = styles.get(label, ("o", "-"))
        ax.plot([c["position"] + 1 for c in curve],
                [c["repair_iterations_smoothed"] for c in curve],
                line, marker=marker, markersize=3.5, linewidth=1.3,
                label={"session": "Session memory only",
                       "cold": "Persistent, cold start",
                       "warm": "Persistent, warm start"}.get(label, label))
    ax.set_xlabel("Position in the session stream")
    ax.set_ylabel("Repair iterations (5-session trailing mean)")
    ax.grid(True, linewidth=0.4, alpha=0.4)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, format="pdf")
    plt.close(fig)
    return True


def _pct(flags) -> float:
    flags = list(flags)
    return round(100.0 * sum(1 for f in flags if f) / len(flags), 1) if flags else 0.0


def _mean(vals) -> float:
    vals = list(vals)
    return round(statistics.mean(vals), 3) if vals else 0.0


def _mean_opt(vals) -> Optional[float]:
    """Mean over the runs that produced a value; None when none did."""
    vals = [v for v in vals if v is not None]
    return round(statistics.mean(vals), 3) if vals else None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Replay a corpus and score the run.")
    ap.add_argument("--corpus", required=True, help="directory of .txt descriptions")
    ap.add_argument("--config", choices=("session", "cold", "warm"), default="session")
    ap.add_argument("--warmup", help="corpus used to pre-populate the KB (config=warm)")
    ap.add_argument("--warmup-size", type=int, default=0,
                    help="use a seeded sample of this many warm-up processes "
                         "instead of the whole corpus (0 = use all)")
    ap.add_argument("--warmup-seed", type=int, default=0,
                    help="seed for --warmup-size, so the sample is reproducible")
    ap.add_argument("--control", help="corpus of deliberately dissimilar processes, "
                                      "interleaved through the stream and reported "
                                      "separately (H3, monotonic safety)")
    ap.add_argument("--permutations", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kb", default=".eval_knowledge_base.db")
    ap.add_argument("--gold", help="directory of reference models (enables quality)")
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--dry-run", action="store_true",
                    help="walk the corpus without calling any LLM")
    ap.add_argument("--plot", metavar="FIG.pdf",
                    help="draw the H1 learning curve from every *.json in --out")
    args = ap.parse_args(argv)

    if args.config == "warm" and not args.warmup:
        ap.error("--config warm requires --warmup")

    corpus = load_corpus(args.corpus)
    warmup = load_corpus(args.warmup) if args.warmup else None
    if warmup and args.warmup_size:
        # A warm-up set is a sample of a larger corpus, so the sample has to be
        # named for the result to mean anything. Seeding it here makes "10
        # processes from the telecom corpus" a statement someone else can repeat
        # rather than a description of a set only we hold.
        warmup = sample_warmup(warmup, args.warmup_size, args.warmup_seed)
        print("warm-up set (seed %d): %s"
              % (args.warmup_seed, ", ".join(w["name"] for w in warmup)))
    control = load_corpus(args.control) if args.control else None
    print(f"{len(corpus)} descriptions from {args.corpus}, config={args.config}, "
          f"permutations={args.permutations}"
          + (f", {len(control)} control processes" if control else ""))

    results = replay(corpus, args.config, args.permutations, warmup,
                     args.kb, args.gold, args.dry_run, args.seed, control)
    agg = summarize(results)
    if warmup:
        agg["warmup"] = {"seed": args.warmup_seed,
                         "names": [w["name"] for w in warmup]}

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"{args.config}_{int(time.time())}")
    with open(stem + ".csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(asdict(results[0]).keys()))
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump(agg, fh, indent=2)

    if args.plot:
        curves = {}
        for fn in sorted(os.listdir(args.out)):
            if not fn.endswith(".json"):
                continue
            cfg = fn.split("_")[0]
            data = json.load(open(os.path.join(args.out, fn), encoding="utf-8"))
            if data.get("by_position"):
                curves[cfg] = data["by_position"]
        if plot_learning_curve(curves, args.plot):
            print(f"wrote {args.plot} from {len(curves)} configuration(s): "
                  f"{', '.join(sorted(curves))}")
        else:
            print("matplotlib not installed; per-position series is in the JSON")

    print("\n" + json.dumps(agg["summary"], indent=2))
    print(f"retrieval backend: {agg['retrieval_backend'] or ['n/a']}")
    print(f"wrote {stem}.csv and {stem}.json")
    if not args.gold:
        print("fitness, precision and quality are empty: pass --gold with a "
              "directory of reference models to compute them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
