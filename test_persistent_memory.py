"""
Tests for the persistent cross-session memory layer.

Runs offline: no LLM, no API key, no network. Exercises abstraction, storage,
retrieval, the self-correcting outcome statistics, and the cross-session
behaviour the extended paper claims.
"""

import os
import tempfile
import unittest
from dataclasses import dataclass, field
from typing import List

from persistent_memory import (
    KnowledgeBase, PatternAbstractor, PatternRetriever, PersistentMemory,
    RepairPattern, build_signature, classify_error, normalize_error,
    extract_context_features, lexical_similarity,
)


@dataclass
class _Attempt:
    error_message: str
    fix_description: str
    success: bool = False


@dataclass
class _Session:
    """Minimal stand-in for SessionMemory."""
    original_description: str = ""
    detected_language: str = "en"
    current_bpmn_xml: str = ""
    is_valid_bpmn: bool = False
    fix_attempts: List[_Attempt] = field(default_factory=list)


class TestTaxonomy(unittest.TestCase):
    def test_classification(self):
        self.assertEqual(classify_error("Task has no outgoing sequence flow"), "structural")
        self.assertEqual(classify_error("historyTimeToLive is required"), "deployment")
        self.assertEqual(
            classify_error("The description mentions a parallel branch but the model uses XOR"),
            "semantic")

    def test_signature_is_stable_across_instances(self):
        a = build_signature('Element "Activity_0f3a1" has no outgoing flow')
        b = build_signature('Element "Activity_99xyz" has no outgoing flow')
        self.assertEqual(a, b)
        self.assertEqual(a, "structural/disconnected-element/missing-outgoing-flow")

    def test_deployment_signature(self):
        sig = build_signature("Camunda rejected: historyTimeToLive not set")
        self.assertEqual(sig, "deployment/missing-attribute/historyTimeToLive")

    def test_normalization_strips_identifiers(self):
        norm = normalize_error('Flow_1a2b3c references "Task_7" 15 times')
        self.assertNotIn("1a2b3c", norm)
        self.assertNotIn("15", norm)


class TestContext(unittest.TestCase):
    def test_size_bands(self):
        small = extract_context_features("<task/>" * 3)
        large = extract_context_features("<task/>" * 15)
        self.assertEqual(small["size_band"], "small")
        self.assertEqual(large["size_band"], "large")

    def test_parallelism_detected_from_text(self):
        ctx = extract_context_features("", "the system simultaneously emails and updates")
        self.assertTrue(ctx["has_parallelism"])


class TestKnowledgeBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.kb = KnowledgeBase(os.path.join(self.tmp, "kb.db"))

    def _pattern(self, action="Insert an XOR gateway after the named activity"):
        return RepairPattern(
            error_category="semantic",
            error_signature="semantic/missing-gateway/conditional-failure-clause",
            repair_action=action,
            context_features={"size_band": "small", "language": "en"},
            success_count=1,
        )

    def test_upsert_then_find(self):
        pid = self.kb.upsert(self._pattern())
        self.assertIsInstance(pid, int)
        found = self.kb.find_exact("semantic/missing-gateway/conditional-failure-clause")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].success_count, 1)

    def test_upsert_merges_identical_pattern(self):
        self.kb.upsert(self._pattern())
        self.kb.upsert(self._pattern())
        found = self.kb.find_exact("semantic/missing-gateway/conditional-failure-clause")
        self.assertEqual(len(found), 1, "identical patterns must merge, not duplicate")
        self.assertEqual(found[0].success_count, 2)

    def test_outcomes_are_self_correcting(self):
        pid = self.kb.upsert(self._pattern())
        before = self.kb.find_exact(self._pattern().error_signature)[0].success_rate
        for _ in range(5):
            self.kb.record_outcome(pid, success=False)
        after = self.kb.find_exact(self._pattern().error_signature)[0].success_rate
        self.assertLess(after, before, "a pattern that stops working must lose standing")

    def test_admin_delete(self):
        pid = self.kb.upsert(self._pattern())
        self.kb.delete(pid)
        self.assertEqual(self.kb.all_patterns(), [])

    def test_stats(self):
        self.kb.upsert(self._pattern())
        self.kb.upsert(RepairPattern(
            error_category="deployment",
            error_signature="deployment/missing-attribute/historyTimeToLive",
            repair_action="Add historyTimeToLive to the process element",
            success_count=3))
        s = self.kb.stats()
        self.assertEqual(s["total_patterns"], 2)
        self.assertEqual(set(s["by_category"]), {"semantic", "deployment"})


class TestAbstractor(unittest.TestCase):
    def test_action_is_generalized(self):
        p = PatternAbstractor().abstract(
            error_message="Activity_88f1 has no outgoing sequence flow",
            fix_description='Connected "Activity_88f1" to Activity_99b2 in narrative order',
        )
        self.assertIsNotNone(p)
        self.assertNotIn("88f1", p.repair_action)
        self.assertNotIn("99b2", p.repair_action)
        self.assertEqual(p.error_category, "structural")

    def test_incomplete_episode_is_skipped(self):
        self.assertIsNone(PatternAbstractor().abstract("", ""))


class TestRetriever(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.kb = KnowledgeBase(os.path.join(self.tmp, "kb.db"))
        # embeddings off: keeps the test deterministic and dependency-free
        self.retriever = PatternRetriever(self.kb, use_embeddings=False)

    def test_exact_match_retrieved(self):
        self.kb.upsert(RepairPattern(
            error_category="deployment",
            error_signature="deployment/missing-attribute/historyTimeToLive",
            repair_action="Add the historyTimeToLive attribute to the process element",
            success_count=12))
        hits = self.retriever.retrieve("Camunda: historyTimeToLive is required")
        self.assertEqual(len(hits), 1)
        self.assertIn("historyTimeToLive", hits[0][0].repair_action)

    def test_unrelated_error_retrieves_nothing(self):
        self.kb.upsert(RepairPattern(
            error_category="deployment",
            error_signature="deployment/missing-attribute/historyTimeToLive",
            repair_action="Add historyTimeToLive", success_count=9))
        hits = self.retriever.retrieve("The model omits an activity described in the text")
        self.assertEqual(hits, [], "irrelevant patterns must be filtered, not surfaced")

    def test_proven_pattern_outranks_unproven(self):
        sig = "structural/disconnected-element/missing-outgoing-flow"
        self.kb.upsert(RepairPattern(error_category="structural", error_signature=sig,
                                     repair_action="Connect it to the next element",
                                     success_count=10))
        self.kb.upsert(RepairPattern(error_category="structural", error_signature=sig,
                                     repair_action="Delete the element",
                                     success_count=0, failure_count=6))
        hits = self.retriever.retrieve("Task has no outgoing flow")
        self.assertGreaterEqual(len(hits), 2)
        self.assertIn("Connect", hits[0][0].repair_action)


class TestCrossSessionLearning(unittest.TestCase):
    """The behaviour the extended paper claims: session N teaches session N+1."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.db = os.path.join(self.tmp, "kb.db")

    def _session_with_repair(self):
        s = _Session(original_description="If payment fails, notify the customer and stop.",
                     is_valid_bpmn=True, current_bpmn_xml="<task/><exclusiveGateway/>")
        s.fix_attempts = [_Attempt(
            error_message="Description states a failure branch but no XOR gateway is present",
            fix_description="Insert an XOR gateway after payment verification and route "
                            "the failure branch to a terminating end event",
            success=True)]
        return s

    def test_lesson_survives_the_session_boundary(self):
        first = PersistentMemory(db_path=self.db, use_embeddings=False)
        self.assertEqual(first.kb.stats()["total_patterns"], 0)
        learned = first.learn_from_session(self._session_with_repair())
        self.assertEqual(len(learned), 1)

        # a brand-new PersistentMemory over the same file == a later session
        second = PersistentMemory(db_path=self.db, use_embeddings=False)
        advice = second.advice_for_repair(
            "The described failure branch is missing an exclusive gateway")
        self.assertIn("XOR gateway", advice)
        self.assertIn("succeeded 1 time", advice)

    def test_cold_start_gives_no_advice(self):
        pm = PersistentMemory(db_path=self.db, use_embeddings=False)
        self.assertEqual(pm.advice_for_repair("anything at all"), "")

    def test_preventive_hints_reach_generation(self):
        pm = PersistentMemory(db_path=self.db, use_embeddings=False)
        pm.learn_from_session(self._session_with_repair())
        hints = pm.advice_for_generation("If the payment fails, notify the user and stop.")
        self.assertIn("XOR gateway", hints)

    def test_override_is_recorded(self):
        pm = PersistentMemory(db_path=self.db, use_embeddings=False)
        pid = pm.learn_from_session(self._session_with_repair())[0]
        pm.note_pattern_used(pid, applied=False)
        self.assertEqual(pm.session_stats()["patterns_overridden"], 1)

    def test_outcome_follows_the_repair_not_the_uptake(self):
        """Standing tracks whether the error went away, not whether advice was taken."""
        pm = PersistentMemory(db_path=self.db, use_embeddings=False)
        pid = pm.learn_from_session(self._session_with_repair())[0]
        rate = lambda: next(x.success_rate for x in pm.kb.all_patterns()
                            if x.pattern_id == pid)
        before = rate()

        pm.note_pattern_used(pid, applied=True)      # the agent followed it
        pm.record_pattern_outcome(pid, resolved=False)   # the error survived
        self.assertEqual(pm.session_stats()["patterns_applied"], 1)
        self.assertLess(rate(), before)

    def test_disabled_memory_is_inert(self):
        pm = PersistentMemory(db_path=self.db, enabled=False)
        self.assertEqual(pm.advice_for_repair("x"), "")
        self.assertEqual(pm.learn_from_session(self._session_with_repair()), [])


class TestSimilarity(unittest.TestCase):
    def test_identical_is_one(self):
        self.assertEqual(lexical_similarity("a b c", "a b c"), 1.0)

    def test_disjoint_is_zero(self):
        self.assertEqual(lexical_similarity("alpha beta", "gamma delta"), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
