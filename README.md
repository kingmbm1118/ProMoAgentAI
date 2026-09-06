# ProMoAgentAI

ProMoAgentAI is a business process modeling application that transforms
natural language descriptions into BPMN 2.0 XML diagrams using a
multi-agent architecture.

⚠️ **Note:**\
This repository contains **an initial version of the codebase intended
for research and demonstration purposes**. The complete implementation
includes additional components that are part of a commercial project and
therefore cannot be fully released at this stage.

The work behind this project was conducted in collaboration with **STC
(Saudi Telecom Company)** as part of research and development efforts in
AI-driven business process modeling.

To support the research community:

-   A **sample dataset** is provided in the `raw/` folder for
    **scientific and academic use**.
-   **Generated results and outputs** from initial experiments are
    available in the `results/` folder.
-   The **full implementation, extended experiments, and additional
    modules** may be released in a future update when permitted.

------------------------------------------------------------------------

# Approach

A single LLM asked to produce BPMN retries blindly when a model fails validation,
and tends to reproduce the error that caused the failure. ProMoAgentAI addresses
this with eleven role-specialized agents coordinated through CrewAI, sharing a
memory of every attempted repair, on two levels:

- **Session memory** records what was tried within one generation task, so the
  agents build on the working parts of earlier attempts instead of starting over.
- **Persistent memory** carries repair patterns across sessions, so a mistake
  corrected once is avoided the next time a similar process is generated.

A three-tier orchestration strategy with automatic fallback adapts the pipeline to
process complexity.

------------------------------------------------------------------------

# Results

All figures are for the configurations described in the paper; reproducing them
requires API access to the respective backbones. The 45-process results and the
persistent-memory results below are from the extended version, currently under
review; the conference version reported 20 processes and no persistent layer.

## Against the ProMoAI baseline, 45 PET processes

| System | Backbone | Quality | Valid BPMN | Iterations |
|---|---|---|---|---|
| ProMoAI (baseline) | GPT-4 | 0.73 | 84.4% | 2.3 |
| ProMoAI (baseline) | Sonnet 4.5 | 0.87 | 88.9% | 2.2 |
| ProMoAgentAI | Sonnet 4.5 | 0.94 | 100.0% | 1.8 |
| ProMoAgentAI | GPT-5.2 | 0.91 | 100.0% | 1.9 |
| ProMoAgentAI | Gemini 3 | 0.93 | 100.0% | 1.7 |

ProMoAgentAI produced valid BPMN in every case (45/45), against 38/45 and 40/45
for the two baseline runs, and the gain holds across all three backbones, which
points at the architecture rather than any single model.

The second baseline row is the like-for-like one: ProMoAI on a backbone
ProMoAgentAI also uses. Read against it, the architecture is worth 8% in quality,
11.1 points of valid generation, and 0.4 of a repair iteration, and the rest of
the distance to the published GPT-4 configuration belongs to the model generation.

## Ablation: multi-agent vs single agent

| Configuration | Backbone | Quality | Valid BPMN |
|---|---|---|---|
| Full system | Sonnet 4.5 | 0.94 | 100.0% |
| Full system | GPT-5.2 | 0.91 | 100.0% |
| Full system | Gemini 3 | 0.93 | 100.0% |
| Single agent | Sonnet 4.5 | 0.88 | 77.8% |
| Single agent | GPT-5.2 | 0.86 | 75.6% |
| Single agent | Gemini 3 | 0.88 | 80.0% |
| **Difference** | | −6% | −22.2 pp |

Quality barely moves without the agents; validity collapses. The
specialized agents matter for getting to a deployable model, not for phrasing.
Across fixing iterations ProMoAgentAI avoided 87% of previously failed
solutions, where the single-agent variant repeated them.

## Persistent memory across a session stream

Gemini 3 backbone, mean over the stream. The session-only column reproduces the
single-session configuration.

| Metric | Session only | Cold start | Warm start |
|---|---|---|---|
| First-attempt validity | 60% | 68% | 78% |
| Repair iterations | 1.7 | 1.5 | 1.4 |
| Quality (F1) | 0.93 | 0.93 | 0.93 |
| Patterns applied / overridden | — | 2.5 / 0.4 | 4.3 / 0.7 |

Cross-session memory does not raise the ceiling on quality, which is already 0.93.
What it changes is how often the first attempt is right: 60% to 78%, with fewer
repair iterations. After the warm-up set and the stream the knowledge base holds
38 distinct repair patterns, 45% structural, 34% semantic and 21% deployment,
with a mean success rate of 86%.

## Industrial deployment, 540 Arabic telecom processes

Over three months the framework processed 540 operational process descriptions at
a telecommunications company. The descriptions are Arabic, unpunctuated and
colloquial, left as collected. Thirty generated models drawn at random were
assessed by domain experts:

| System | Correct on first pass | 95% CI |
|---|---|---|
| ProMoAgentAI | 83% (25/30) | 66-93% |
| Single-LLM baseline | 67% (20/30) | 49-81% |

Thirty models are too few to separate those rates (Fisher's exact test gives
p ≈ 0.23), so read this as evidence that the framework works on the corpus at
all, not as a measured advantage over a single model; the PET results above are
where the comparison is automatic and the sample larger. Documentation effort
fell from 4-6 hours to 15-20 minutes per process, on practitioner estimates
rather than instrumented timings.

This evaluation was expert manual review, so it has no reference models and no
counterpart in `evaluate.py`.

------------------------------------------------------------------------

# Reproducing the numbers

`evaluate.py` replays a corpus through the pipeline and reports the quantities
the tables above are built from.

``` bash
# session memory only
python evaluate.py --corpus raw/pet --config session --permutations 5 --out results/eval

# persistent layer, empty knowledge base
python evaluate.py --corpus raw/pet --config cold --permutations 5 --out results/eval

# persistent layer, knowledge base warmed on a disjoint corpus
python evaluate.py --corpus raw/pet --config warm \
    --warmup raw/telecom/moderate --warmup-size 10 --warmup-seed 0 \
    --permutations 5 --out results/eval

# monotonic safety: dissimilar processes spread through the stream
python evaluate.py --corpus raw/pet --config cold --permutations 5 \
    --control path/to/dissimilar --out results/eval

# walk the corpus without spending an API call
python evaluate.py --corpus raw/pet --config session --dry-run
```

`--warmup-size` draws a seeded sample of the warm-up corpus. The chosen
descriptions are printed at the start of the run and stored in the JSON, so a
published warm-start result names the ten processes that produced it.

Control processes meet the knowledge base at every stage of its growth, do not
advance the stream position the learning curve is plotted against, and are
summarised under `control` in the JSON rather than mixed into the benchmark
means.

It writes a per-process CSV and a JSON summary carrying mean and standard
deviation across permutations for first-attempt validity, repair iterations,
and patterns applied versus overridden. Each permutation starts
from a fresh knowledge base, so a cold start stays cold.

The JSON also carries a `by_position` series: the same metrics aggregated by
position in the stream rather than by permutation, which is the learning curve.
After running all three configurations into the same `--out`, draw it with:

``` bash
python evaluate.py --corpus raw/pet --config session --out results/eval \
    --plot learning_curve.pdf
```

That reads every `*.json` in `--out` and plots one line per configuration, as a
vector PDF sized for a two-column manuscript.

## Conformance quality

Pass `--gold` with a directory of reference models, one per description, named to
match the input file:

``` bash
python build_pet_gold.py --out gold/pet          # once, downloads PET v1.1
python evaluate.py --corpus raw/pet --config session --gold gold/pet
```

Each reference is played out to a log of its permitted traces and the generated
model is replayed against that log, giving token-based-replay fitness,
ET-conformance precision, and their harmonic mean. Play-out is exhaustive where
the reference admits finitely many traces and bounded-random otherwise, with
loops unrolled at most twice. This step needs `pm4py`.

`build_pet_gold.py` derives the reference models from the PET v1.1 annotations:
activities and XOR/AND gateways become nodes, `flow` relations become sequence
flows, condition specifications are spliced onto the flows they label, and
`same gateway` mentions are merged. Implicit merges get an explicit exclusive
join, since PET never puts two outgoing flows on an activity. Three of the 45
references reach no final marking because an exclusive split feeds a parallel
join; the harness reports them as unscorable rather than scoring the generated
model against a deadlock, so quality rests on 42 processes. Reference labels are
the annotated verb and generated labels add the actor, so both sides are
normalized to the verb before replay.

------------------------------------------------------------------------

# Prerequisites

-   Python 3.8+
-   An API key for at least one supported backbone
-   Docker (optional, for Camunda)

------------------------------------------------------------------------

# Installation

## 1. Clone the repository

``` bash
git clone https://github.com/kingmbm1118/ProMoAgentAI.git
cd ProMoAgentAI
```

## 2. Install dependencies

``` bash
pip install -r requirements.txt
```

## 3. Configure environment

Create a `.env` file based on `.env.example`:

``` env
MODEL_NAME="sonnet-4.5"

ANTHROPIC_API_KEY="your_anthropic_api_key_here"
OPENAI_API_KEY="your_openai_api_key_here"
GOOGLE_API_KEY="your_google_api_key_here"

CAMUNDA_URL="http://localhost:8080"
CAMUNDA_USERNAME="demo"
CAMUNDA_PASSWORD="demo"
```

------------------------------------------------------------------------

# Model Selection

ProMoAgentAI supports multiple LLMs for BPMN generation.

  Model           Quality Score   Valid BPMN   Avg Iterations
  --------------- --------------- ------------ ----------------
  Gemini          0.93            100.0%       1.7
  Claude Sonnet   0.94            100.0%       1.8
  GPT             0.91            100.0%       1.9

To switch models, modify the `MODEL_NAME` in the `.env` file.

## Weighted hybrid ensemble

Instead of committing to one backbone, generation can run on every backbone that
has an API key and select between the candidates:

``` env
ENSEMBLE_ENABLED="true"
ENSEMBLE_BACKBONES=""            # empty = all available; or "gemini-3,sonnet-4.5"
ENSEMBLE_ADAPT_WEIGHTS="true"
```

Each candidate is scored, then ranked by

    combined = quality × weight² × (1 + 0.15 × agreement)

- **quality** — structural checks on the candidate BPMN: references resolve,
  everything reachable and co-reachable, no implicit forks, no deadlocking
  parallel gateway, diagram interchange present, plus the project's own
  `validate_bpmn_comprehensive`.
- **weight** — a per-backbone prior seeded from the quality scores in the table
  above, then adapted by exponential moving average and persisted in
  `.ensemble_weights.json`.
- **agreement** — how closely a candidate matches what the other backbones
  produced for the same description, rewarding consensus.

The three priors (0.93 / 0.94 / 0.91) sit close together, so quality does most of
the discriminating and the prior mainly breaks near-ties; the squared exponent is
what keeps it from being noise. With fewer than two keys configured the ensemble
degrades to single-model generation, and any ensemble failure falls back to
`MODEL_NAME` rather than aborting the run.

The ensemble is **disabled in every experiment reported in the paper**, so the
published numbers are attributable to the agent architecture and the memory
layers rather than to model selection.

``` bash
python test_hybrid_llm.py        # 27 offline tests, no API keys needed
```

The ensemble is **not** part of the published evaluation above, which reports each
backbone run separately. It is an implementation capability; treat its behaviour as
unmeasured until you run it.

------------------------------------------------------------------------

# Data

```
raw/                          input: natural-language descriptions
├── telecom/simple/           200 Arabic descriptions, 12-45 words
├── telecom/moderate/         200 Arabic descriptions, 26-72 words
├── telecom/advanced/         140 Arabic descriptions, 78-118 words
└── pet/                       45 English descriptions, PET benchmark

results/                      output: generated BPMN 2.0
├── telecom/{simple,moderate,advanced}/
└── pet/

gold/                         reference models for conformance scoring
└── pet/                       45 models built by build_pet_gold.py
```

Filenames correspond: `raw/pet/doc-1.1.txt` produces `results/pet/doc-1.1.bpmn`.

The telecom descriptions are Arabic and unpunctuated, written the way users
actually write. They are left as collected rather than cleaned up, since tidying
them would make the task easier than the one reported above.

------------------------------------------------------------------------

# Usage

Start the application:

``` bash
streamlit run app.py
```

Steps:

1.  Enter your business process description in natural language
2.  Click **Generate BPMN Process**
3.  View the generated diagram
4.  Download the BPMN file

Batch generation over a directory:

``` bash
python batch_processor.py --input raw/telecom/simple --out results/telecom/simple
```

------------------------------------------------------------------------

# Project Structure

    promoagentai/
    ├── app.py                     # Streamlit interface
    ├── orchestrator.py            # multi-agent workflow coordination
    ├── agents.py                  # agent definitions and LLM factory
    ├── hybrid_llm.py              # weighted hybrid ensemble
    ├── session_memory.py          # within-session memory
    ├── persistent_memory.py       # cross-session repair patterns (SQLite)
    ├── validation.py              # BPMN validation
    ├── bpmn_viewer.py
    ├── bpmn_uploader.py
    ├── batch_processor.py
    ├── config.py
    │
    ├── raw/                       # input descriptions
    ├── results/                   # generated BPMN
    │
    ├── test_hybrid_llm.py         # 27 tests
    ├── test_persistent_memory.py  # 23 tests
    ├── requirements.txt
    └── .env

------------------------------------------------------------------------

# Example Process Description

**Customer Order Process**

"A customer places an order online. The system confirms the payment. If
the payment fails, the customer is notified and the process ends.
Otherwise, the order is sent to the warehouse. A staff member packs the
items and hands them to the courier. Once delivered, the system updates
the status and sends a confirmation email to the customer."

------------------------------------------------------------------------

# Future Work

Planned updates include:

-   Release of extended experimental pipelines
-   Additional BPMN validation agents
-   More datasets for process modeling
-   Improved evaluation benchmarks
-   Expanded documentation and tutorials

Subject to licensing and commercial constraints, parts of the **full
system and experiments will be made available in future releases.**

------------------------------------------------------------------------

# Citation

The framework was first published at ICEIS 2026:

``` bibtex
@inproceedings{promoagentai2026,
  author    = {AbdelWahab, Mahmoud B. M. and Mazen, Sherif A. and Helal, Iman M. A.},
  title     = {{ProMoAgentAI}: A Multi-Agent Collaborative Framework for Robust
               {BPMN} Generation with Cumulative Learning},
  booktitle = {Proceedings of the 28th International Conference on Enterprise
               Information Systems (ICEIS 2026), Volume 1},
  pages     = {455--465},
  publisher = {SCITEPRESS},
  year      = {2026},
  doi       = {10.5220/0014722300004018}
}
```

The persistent cross-session memory layer, the stream-replay evaluation and the
45-process results are from an extended version, "Persistent Cross-Session Memory
for Multi-Agent BPMN Generation", under review at Lecture Notes in Business
Information Processing (LNBIP).

------------------------------------------------------------------------

# Authors

- [Mahmoud Boghdady](https://www.linkedin.com/in/mahmoud-boghdady-msc-pmp%C2%AE-6b694033/)
- [Dr. Sherif Mazen](https://www.linkedin.com/in/dr-sherif-mazen-9a349222/)
- [Iman Helal](https://www.linkedin.com/in/iman-helal-1819b813/)

------------------------------------------------------------------------

# License

MIT License

Copyright (c) 2026 ProMoAgentAI
