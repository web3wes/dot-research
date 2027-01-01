# General Research Harness & Methodology (`v11`)

A **portable, domain-agnostic research operating system and executable Python harness** for autonomous AI agents and human-AI research teams tackling hard scientific, engineering, modeling, or empirical problems in **any domain** (zero audio dependencies, zero third-party packages, Python 3.9+ stdlib only).

Everything general and portable lives inside **[`research-methodology-v11/`](research-methodology-v11/)**.

---

## Point Your Agent Here (Copy-Paste Prompts)

### Mode 1 — Single Autonomous Research Agent (Fastest Start)
Clone or attach [`research-methodology-v11/`](research-methodology-v11/) and give your agent:

> Read `methodology/research-methodology-v11/AGENT_PROMPT.md` and `methodology/research-methodology-v11/core/` and apply this methodology to my problem below. Own the question map, evidence history, pre-registered predictions, controls, next decisions, and living handoff. Work through authorized steps without waiting for routine prompts. Tell me what changes the decision, where evidence runs out, and when my judgment is required.
>
> **Objective:** [describe the problem, desired outcome, and success criterion]
> **Inputs & Constraints:** [available data/tools, budget, time, safety boundaries]

### Mode 2 — Multi-Agent Research Team (Recommended for High-Stakes Work)
1. **Coordinator (Lead Researcher):** Point at [`AGENT_PROMPT.md`](research-methodology-v11/AGENT_PROMPT.md), [`roles/TEAM_ARCHITECTURE.md`](research-methodology-v11/roles/TEAM_ARCHITECTURE.md), and [`roles/ROLE_COORDINATOR.md`](research-methodology-v11/roles/ROLE_COORDINATOR.md).
2. **Independent Research Director (`E6` Two-Phase Blind Oversight):** Run in a separate context using [`START_DIRECTOR.md`](research-methodology-v11/START_DIRECTOR.md) — audits primary evidence and seals Phase 1 before reading team verdicts.
3. **Blind Data Custodian (if using held-out/blind test sets):** Run in a separate context using [`roles/ROLE_CUSTODIAN.md`](research-methodology-v11/roles/ROLE_CUSTODIAN.md) and [`core/06_BLIND_CUSTODY.md`](research-methodology-v11/core/06_BLIND_CUSTODY.md).
4. **Domain Specialists (`2–4` roles):** Instantiate from [`roles/ROLE_SPECIALIST_TEMPLATE.md`](research-methodology-v11/roles/ROLE_SPECIALIST_TEMPLATE.md) (e.g., Mechanism/Physics, Statistical Modeling, Measurement/Observer Design, Domain Edge Cases).

### Mode 3 — Add Independent Oversight to an Existing Project
Point a separate reviewer agent at [`START_DIRECTOR.md`](research-methodology-v11/START_DIRECTOR.md) alone to layer `E6` blind oversight onto your existing codebase without changing your workflow.

---

## Verify the Harness Locally (Zero External Dependencies)

```bash
git clone https://github.com/web3wes/dot-research.git
cd dot-research/methodology/research-methodology-v11
python -I -B tools/verify_kit.py
```

Expected output: `ALL KIT CHECKS PASSED (5/5)!` (validates kit schema & zero-leak hygiene, `E6` blind boundaries & SHA-256 sealing, tie-preserving `M=10` ECE calibration + Principle 8 cut-out, live `sys.addaudithook` runtime custody isolation, and `ST-9` numerical scale-horizon contracts).

---

## Complete Map of `research-methodology-v11/`

### Entry Points & Prompts
| File | Purpose |
|---|---|
| [`research-methodology-v11/README.md`](research-methodology-v11/README.md) | Kit overview, 3 Quick Start modes, and full architecture map |
| [`research-methodology-v11/AGENT_PROMPT.md`](research-methodology-v11/AGENT_PROMPT.md) | Universal researcher instructions (single-agent or team coordinator) |
| [`research-methodology-v11/START_DIRECTOR.md`](research-methodology-v11/START_DIRECTOR.md) | Independent Research Director setup & `E6` two-phase blind mandate |

### Core Principles & Operating Rules (`core/`)
| File | Purpose |
|---|---|
| [`core/01_EVIDENCE_PRESERVATION.md`](research-methodology-v11/core/01_EVIDENCE_PRESERVATION.md) | Preserve raw observations, avoid destructive summarization/averaging, pair reductions with collision controls |
| [`core/02_PERCEPTUAL_SYNTHESIS.md`](research-methodology-v11/core/02_PERCEPTUAL_SYNTHESIS.md) | Principles 1–7: internal modes vs. external sensors, residual/constraint fusion, proving achievability vs. exact observability limits |
| [`core/03_INFERRED_INFORMATION_P8.md`](research-methodology-v11/core/03_INFERRED_INFORMATION_P8.md) | Principle 8 (`8.1–8.6`): measure first / infer second, explicit provenance (`measured` / `inferred` / `abstained`), calibrated confidence, reversible cut-out |
| [`core/04_EXPERIMENTAL_DISCIPLINE.md`](research-methodology-v11/core/04_EXPERIMENTAL_DISCIPLINE.md) | Attribution before intervention, 1-factor contrasts, observer parity, plateau allocation, 1-adjustment cap, retired-hypothesis ledger, separate scientific vs. custody grades |
| [`core/05_GOVERNANCE_AND_E6.md`](research-methodology-v11/core/05_GOVERNANCE_AND_E6.md) | `E6` Two-Phase Blind Protocol (`<!-- E6_PHASE2_BOUNDARY -->`), neutral pre-boundary reporting, SHA-locked code-before-run (`ST-1..ST-9`), synthetic `--selftest` |
| [`core/06_BLIND_CUSTODY.md`](research-methodology-v11/core/06_BLIND_CUSTODY.md) | Physical & runtime `sys.addaudithook` isolation, cryptographic seals, one-shot blind test retirement (`0 -> 1`), zero-leak scanning, blinded human evaluation |
| [`core/07_LESSONS_APPENDIX.md`](research-methodology-v11/core/07_LESSONS_APPENDIX.md) | Domain-abstracted empirical failure modes (`#1–#15`) and the concrete rule preventing each |
| [`core/08_PRODUCTION_INTEGRATION.md`](research-methodology-v11/core/08_PRODUCTION_INTEGRATION.md) | Lab-to-production contracts, proxy retirement, binary retrain triggers, dry-run simulation, anti-override handoffs, retrieval anti-hubness, `ST-9` scale-horizon contracts |

### Swappable Multi-Agent Roles (`roles/`)
| File | Purpose |
|---|---|
| [`roles/TEAM_ARCHITECTURE.md`](research-methodology-v11/roles/TEAM_ARCHITECTURE.md) | Operating guide for Single-Agent vs. Multi-Role Swarm |
| [`roles/ROLE_COORDINATOR.md`](research-methodology-v11/roles/ROLE_COORDINATOR.md) | Coordinator / Lead Researcher responsibilities |
| [`roles/ROLE_CUSTODIAN.md`](research-methodology-v11/roles/ROLE_CUSTODIAN.md) | Blind Data Custodian & Evaluator boundaries |
| [`roles/ROLE_SPECIALIST_TEMPLATE.md`](research-methodology-v11/roles/ROLE_SPECIALIST_TEMPLATE.md) | Reusable template for domain-specific specialist agents |
| [`roles/team_roster.template.json`](research-methodology-v11/roles/team_roster.template.json) | Machine-readable team roster schema |

### Study & Governance Templates (`templates/`)
| File | Purpose |
|---|---|
| [`templates/PROTOCOL.template.md`](research-methodology-v11/templates/PROTOCOL.template.md) | Pre-run study charter/protocol with locked predictions & `E6` boundary |
| [`templates/REPORT.template.md`](research-methodology-v11/templates/REPORT.template.md) | Two-phase empirical report (neutral primary facts above boundary) |
| [`templates/DIRECTOR_LOG.template.md`](research-methodology-v11/templates/DIRECTOR_LOG.template.md) | Append-only Director Phase 1 (sealed) + Phase 2 (reconciled) oversight log |
| [`templates/LEARNINGS.template.md`](research-methodology-v11/templates/LEARNINGS.template.md) | Persistent discoveries, counterexamples, errata, and retired directions |
| [`templates/HANDOFF.template.md`](research-methodology-v11/templates/HANDOFF.template.md) | Living project state & cross-session handoff template |
| [`templates/predictions.template.json`](research-methodology-v11/templates/predictions.template.json) | Machine-checkable prediction schema separating `scientific` vs. `custody` grades |

### Executable Zero-Dependency Python Harness (`tools/`)
| File | Purpose |
|---|---|
| [`tools/custody_guard.py`](research-methodology-v11/tools/custody_guard.py) | Live `sys.addaudithook` filesystem/path boundary guard, SHA-256 locker, leak scanner, one-shot blind retirement receipt (`0 -> 1`) |
| [`tools/e6_check.py`](research-methodology-v11/tools/e6_check.py) | Validates `E6` boundary hygiene, neutral pre-boundary text, Phase 1 seal hashes, and prediction ledgers |
| [`tools/calibration.py`](research-methodology-v11/tools/calibration.py) | Adaptive tie-preserving equal-mass `M=10` ECE, Brier score, and Principle 8 reversible cut-out evaluator |
| [`tools/verify_kit.py`](research-methodology-v11/tools/verify_kit.py) | End-to-end 5-stage self-test verifying all tools, schemas, and hygiene invariants |

---

## Companion Project-Origin Specs (Audio-Specific Reference Only)

The three standalone documents below in this folder are the original audio-research branch (`R71-Branch-G`) specifications from which the domain-agnostic `v11` kit above was extracted. **For general research in other domains, point your agents strictly at [`research-methodology-v11/`](research-methodology-v11/).**

- [`METHODOLOGY_PERCEPTUAL_SYNTHESIS.md`](METHODOLOGY_PERCEPTUAL_SYNTHESIS.md) — original Principles 1–7 addendum (`R71-Branch-G`)
- [`METHODOLOGY_PERCEPTUAL_SYNTHESIS_P8.md`](METHODOLOGY_PERCEPTUAL_SYNTHESIS_P8.md) — original Principle 8 inferred-layer addendum (`R71-Branch-G`)
- [`CUSTODIAN_PROTOCOL.md`](CUSTODIAN_PROTOCOL.md) — original `R71-Branch-G` blind custodian & export verification log
