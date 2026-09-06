#!/usr/bin/env python3
"""
Offline tests for the weighted hybrid ensemble.

No API keys and no network: generation is a stub, so what is under test is the
scoring, the weighting, the agreement measure and the selection rule.

Run:  python test_hybrid_llm.py
"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_llm import (          # noqa: E402
    Candidate, WeightStore, WeightedHybridGenerator,
    agreement_score, score_quality, structural_signature,
)

NS = ('xmlns:bpmn="http://www.omg.org/spec/BPMN/20100524/MODEL" '
      'xmlns:bpmndi="http://www.omg.org/spec/BPMN/20100524/DI" '
      'xmlns:dc="http://www.omg.org/spec/DD/20100524/DC" '
      'xmlns:di="http://www.omg.org/spec/DD/20100524/DI"')


def model(tasks=("Review request", "Approve request"), broken_ref=False,
          implicit_fork=False, with_di=True, deadlock_gateway=False):
    """Build a small well-formed BPMN, optionally with one specific defect."""
    ids = ["Task_%d" % i for i in range(len(tasks))]
    nodes = ['<bpmn:startEvent id="StartEvent_1" name="Start"><bpmn:outgoing>Flow_0</bpmn:outgoing></bpmn:startEvent>']
    for i, (tid, name) in enumerate(zip(ids, tasks)):
        outs = "<bpmn:outgoing>Flow_%d</bpmn:outgoing>" % (i + 1)
        if implicit_fork and i == 0:
            outs += "<bpmn:outgoing>Flow_x</bpmn:outgoing>"
        nodes.append('<bpmn:task id="%s" name="%s"><bpmn:incoming>Flow_%d</bpmn:incoming>%s</bpmn:task>'
                     % (tid, name, i, outs))
    nodes.append('<bpmn:endEvent id="EndEvent_1" name="Done"><bpmn:incoming>Flow_%d</bpmn:incoming></bpmn:endEvent>'
                 % len(ids))

    chain = ["StartEvent_1"] + ids + ["EndEvent_1"]
    flows = []
    for i in range(len(chain) - 1):
        tgt = "NoSuchNode" if (broken_ref and i == 0) else chain[i + 1]
        flows.append('<bpmn:sequenceFlow id="Flow_%d" sourceRef="%s" targetRef="%s"/>'
                     % (i, chain[i], tgt))
    if implicit_fork:
        flows.append('<bpmn:sequenceFlow id="Flow_x" sourceRef="%s" targetRef="EndEvent_1"/>' % ids[0])

    if deadlock_gateway:
        # a genuine 2-in/2-out parallel gateway, wired with real sequence flows:
        # the scorer reads topology off sourceRef/targetRef, not the
        # <incoming>/<outgoing> hints, so the flows are what make this a defect
        nodes.append('<bpmn:parallelGateway id="Gateway_Bad"/>')
        flows += [
            '<bpmn:sequenceFlow id="Flow_g1" sourceRef="StartEvent_1" targetRef="Gateway_Bad"/>',
            '<bpmn:sequenceFlow id="Flow_g2" sourceRef="%s" targetRef="Gateway_Bad"/>' % ids[0],
            '<bpmn:sequenceFlow id="Flow_g3" sourceRef="Gateway_Bad" targetRef="%s"/>' % ids[-1],
            '<bpmn:sequenceFlow id="Flow_g4" sourceRef="Gateway_Bad" targetRef="EndEvent_1"/>',
        ]

    di = ""
    if with_di:
        shapes = "".join(
            '<bpmndi:BPMNShape id="%s_di" bpmnElement="%s"><dc:Bounds x="%d" y="100" width="100" height="80"/></bpmndi:BPMNShape>'
            % (n, n, 100 + 150 * i) for i, n in enumerate(chain))
        edges = "".join(
            '<bpmndi:BPMNEdge id="Flow_%d_di" bpmnElement="Flow_%d"><di:waypoint x="1" y="1"/><di:waypoint x="2" y="2"/></bpmndi:BPMNEdge>'
            % (i, i) for i in range(len(chain) - 1))
        di = ('<bpmndi:BPMNDiagram id="D"><bpmndi:BPMNPlane id="P" bpmnElement="Process_1">'
              + shapes + edges + "</bpmndi:BPMNPlane></bpmndi:BPMNDiagram>")

    return ('<?xml version="1.0" encoding="UTF-8"?>'
            '<bpmn:definitions %s id="Definitions_1" targetNamespace="http://test">'
            '<bpmn:process id="Process_1" isExecutable="false">%s%s</bpmn:process>%s'
            '</bpmn:definitions>' % (NS, "".join(nodes), "".join(flows), di))


class TestQualityScoring(unittest.TestCase):

    def test_garbage_scores_zero(self):
        for bad in ("", "   ", "not xml at all", "<bpmn:definitions><unclosed>"):
            q, _ = score_quality(bad)
            self.assertEqual(q, 0.0, "expected 0 for %r" % bad[:20])

    def test_well_formed_scores_high(self):
        q, d = score_quality(model())
        self.assertGreater(q, 0.85, d)
        self.assertEqual(d["refs_resolve"], 1.0)
        self.assertEqual(d["reachable"], 1.0)

    def test_broken_reference_costs_score(self):
        good, _ = score_quality(model())
        bad, d = score_quality(model(broken_ref=True))
        self.assertLess(bad, good)
        self.assertLess(d["refs_resolve"], 1.0)

    def test_implicit_fork_detected(self):
        _, d = score_quality(model(implicit_fork=True))
        self.assertLess(d["no_implicit_forks"], 1.0)

    def test_deadlocking_parallel_gateway_detected(self):
        _, d = score_quality(model(deadlock_gateway=True))
        self.assertEqual(d["no_deadlock_gateway"], 0.0)

    def test_missing_diagram_costs_score(self):
        with_di, _ = score_quality(model(with_di=True))
        without, d = score_quality(model(with_di=False))
        self.assertLess(without, with_di)
        self.assertEqual(d["di_shapes"], 0.0)

    def test_process_without_nodes_is_near_zero(self):
        xml = ('<?xml version="1.0"?><bpmn:definitions %s>'
               '<bpmn:process id="P"/></bpmn:definitions>' % NS)
        q, _ = score_quality(xml)
        self.assertLessEqual(q, 0.1)


class TestAgreement(unittest.TestCase):

    def test_identical_models_agree_fully(self):
        a = structural_signature(model())
        b = structural_signature(model())
        self.assertAlmostEqual(agreement_score(a, [b]), 1.0, places=5)

    def test_disjoint_models_barely_agree(self):
        a = structural_signature(model(("Review request", "Approve request")))
        b = structural_signature(model(("Ship pallet", "Invoice customer")))
        self.assertLess(agreement_score(a, [b]), 0.4)

    def test_no_others_means_no_agreement(self):
        self.assertEqual(agreement_score(structural_signature(model()), []), 0.0)

    def test_partial_overlap_lands_in_between(self):
        a = structural_signature(model(("Review request", "Approve request")))
        b = structural_signature(model(("Review request", "Reject request")))
        s = agreement_score(a, [b])
        self.assertGreater(s, 0.2)
        self.assertLess(s, 1.0)


class TestWeightStore(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        self.tmp.close()
        os.unlink(self.tmp.name)
        self.store = WeightStore(self.tmp.name)

    def tearDown(self):
        if os.path.exists(self.tmp.name):
            os.unlink(self.tmp.name)

    def test_seeds_from_paper_scores(self):
        from config import Config
        for name, cfg in Config.MODEL_CONFIGS.items():
            self.assertAlmostEqual(self.store.get(name), cfg["paper_score"], places=6)

    def test_normalised_weights_sum_to_one(self):
        names = list(self.store.weights)
        norm = self.store.normalised(names)
        self.assertAlmostEqual(sum(norm.values()), 1.0, places=6)

    def test_update_moves_weight_towards_observed(self):
        name = list(self.store.weights)[0]
        before = self.store.get(name)
        self.store.update(name, 0.0)
        self.assertLess(self.store.get(name), before)

    def test_weight_never_falls_to_zero(self):
        name = list(self.store.weights)[0]
        for _ in range(200):
            self.store.update(name, 0.0)
        self.assertGreater(self.store.get(name), 0.0)

    def test_weights_persist_across_instances(self):
        name = list(self.store.weights)[0]
        self.store.update(name, 0.1)
        expected = self.store.get(name)
        self.assertAlmostEqual(WeightStore(self.tmp.name).get(name), expected, places=6)


class TestSelection(unittest.TestCase):
    """The ensemble must pick on merit, not on whichever backbone answered first."""

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        self.tmp.close()
        os.unlink(self.tmp.name)
        self.store = WeightStore(self.tmp.name)
        self.backbones = ["sonnet-4.5", "gpt-5.2", "gemini-3"]

    def tearDown(self):
        if os.path.exists(self.tmp.name):
            os.unlink(self.tmp.name)

    def _gen(self, mapping):
        return lambda name, desc: mapping[name]

    def test_best_candidate_wins_regardless_of_prior(self):
        # the lowest-prior backbone produces the only clean model
        gen = self._gen({
            "sonnet-4.5": model(broken_ref=True),
            "gemini-3": model(with_di=False),
            "gpt-5.2": model(),
        })
        ens = WeightedHybridGenerator(self.store, self.backbones, adapt=False)
        res = ens.generate("desc", gen)
        self.assertEqual(res.winner, "gpt-5.2")
        self.assertTrue(res.used_ensemble)

    def test_failing_backbone_does_not_sink_the_run(self):
        def gen(name, desc):
            if name == "sonnet-4.5":
                raise RuntimeError("api down")
            return model()
        ens = WeightedHybridGenerator(self.store, self.backbones, adapt=False)
        res = ens.generate("desc", gen)
        self.assertNotEqual(res.winner, "sonnet-4.5")
        self.assertTrue(any(c.error for c in res.candidates))

    def test_all_backbones_failing_raises(self):
        def gen(name, desc):
            raise RuntimeError("api down")
        ens = WeightedHybridGenerator(self.store, self.backbones, adapt=False)
        with self.assertRaises(RuntimeError):
            ens.generate("desc", gen)

    def test_all_returning_garbage_raises(self):
        ens = WeightedHybridGenerator(self.store, self.backbones, adapt=False)
        with self.assertRaises(RuntimeError):
            ens.generate("desc", lambda n, d: "not xml")

    def test_single_backbone_degrades_to_single_model(self):
        ens = WeightedHybridGenerator(self.store, ["gemini-3"], adapt=False)
        res = ens.generate("desc", self._gen({"gemini-3": model()}))
        self.assertEqual(res.winner, "gemini-3")
        self.assertFalse(res.used_ensemble)

    def test_no_backbone_raises(self):
        ens = WeightedHybridGenerator(self.store, [], adapt=False)
        with self.assertRaises(RuntimeError):
            ens.generate("desc", lambda n, d: model())

    def test_prior_breaks_a_tie(self):
        # identical output everywhere, so only the weight can decide
        ens = WeightedHybridGenerator(self.store, self.backbones, adapt=False)
        res = ens.generate("desc", lambda n, d: model())
        best = max(self.backbones, key=self.store.get)
        self.assertEqual(res.winner, best)

    def test_agreement_lifts_the_consensus_candidate(self):
        # two backbones converge; the third is different but equally clean
        shared = model(("Review request", "Approve request"))
        odd = model(("Ship pallet", "Invoice customer"))
        gen = self._gen({"sonnet-4.5": shared, "gpt-5.2": shared, "gemini-3": odd})
        ens = WeightedHybridGenerator(self.store, self.backbones, adapt=False)
        res = ens.generate("desc", gen)
        by = {c.model_name: c for c in res.candidates if c.ok}
        self.assertGreater(by["sonnet-4.5"].agreement, by["gemini-3"].agreement)

    def test_every_candidate_is_reported(self):
        ens = WeightedHybridGenerator(self.store, self.backbones, adapt=False)
        res = ens.generate("desc", lambda n, d: model())
        self.assertEqual({c.model_name for c in res.candidates}, set(self.backbones))
        self.assertTrue(res.log)

    def test_adaptation_penalises_a_persistently_bad_backbone(self):
        gen = self._gen({
            "sonnet-4.5": model(),
            "gpt-5.2": model(),
            "gemini-3": model(broken_ref=True, with_di=False),
        })
        ens = WeightedHybridGenerator(self.store, self.backbones, adapt=True)
        before = self.store.get("gemini-3")
        for _ in range(5):
            ens.generate("desc", gen)
        self.assertLess(self.store.get("gemini-3"), before)
        self.assertGreater(self.store.get("sonnet-4.5"), self.store.get("gemini-3"))

    def test_combined_score_is_the_ranking_used(self):
        ens = WeightedHybridGenerator(self.store, self.backbones, adapt=False)
        res = ens.generate("desc", self._gen({
            "sonnet-4.5": model(broken_ref=True),
            "gpt-5.2": model(),
            "gemini-3": model(implicit_fork=True),
        }))
        usable = sorted([c for c in res.candidates if c.ok],
                        key=lambda c: c.combined, reverse=True)
        self.assertEqual(usable[0].model_name, res.winner)


if __name__ == "__main__":
    unittest.main(verbosity=2)
