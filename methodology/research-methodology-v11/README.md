# Research Methodology `v11` — Portable, Domain-Agnostic Starter Kit

A self-contained, battle-tested research operating system for autonomous AI agents and human-AI research teams working on hard scientific, engineering, modeling, or empirical problems in **any domain**.

It unifies disciplined `v10` experimental methodology with nine major field-tested upgrades:
1. **Evidence Preservation, Anti-Averaging & Cancellation/Frame Controls** (`core/01_EVIDENCE_PRESERVATION.md`)
2. **Multi-Modal Perceptual Synthesis (`Principles 1–7`)** (`core/02_PERCEPTUAL_SYNTHESIS.md`)
3. **Principle 8 — Inferred Information With Confidence, Tracking & Reversible Cut-Out** (`core/03_INFERRED_INFORMATION_P8.md`)
4. **Attribution-Before-Intervention, Observer Parity & Hard Anti-Loop Caps** (`core/04_EXPERIMENTAL_DISCIPLINE.md`)
5. **`E6` Two-Phase Blind Independent Oversight & SHA-Locked Code-Before-Run (`ST-1..ST-9`)** (`core/05_GOVERNANCE_AND_E6.md`)
6. **Cryptographic Blind Custody, Runtime Audit Hooks & One-Shot Test Retirement (`0 -> 1`)** (`core/06_BLIND_CUSTODY.md`)
7. **Lab-to-Production Integration, Proxy Retirement & Scale-Transition Contracts** (`core/08_PRODUCTION_INTEGRATION.md`)
8. **Swappable Single-Agent or Multi-Agent Swarm Architecture** (`roles/`)
9. **Zero-Dependency Python 3 Enforcement Tools** (`tools/`)

---

## Quick Start

### Option A — Single Autonomous Research Agent (Fastest Start)
Attach this folder (or `research-methodology-v11.zip`) to a new agent and paste:

> Read `AGENT_PROMPT.md` and `core/` inside `research-methodology-v11/` and apply this methodology to my problem below. Own the question map, evidence history, pre-registered predictions, controls, next decisions, and living handoff. Work through authorized steps without waiting for routine prompts. Tell me what changes the decision, where evidence runs out, and when my judgment is required.
>
> **Objective:** [describe the problem, desired outcome, and success criterion]
> **Inputs & Constraints:** [available data/tools, budget, time, safety boundaries]

### Option B — Full Multi-Agent Research Team (Recommended for High-Stakes Problems)
1. Start the **Coordinator** (Lead Researcher) with `AGENT_PROMPT.md` + `roles/TEAM_ARCHITECTURE.md` + `roles/ROLE_COORDINATOR.md`.
2. Spin up an **Independent Research Director** in a separate context using `START_DIRECTOR.md` (`E6` Two-Phase Blind Protocol — seals Phase 1 before reading team verdicts).
3. If your problem involves held-out or blind evaluation data, spin up a separate **Data Custodian** using `roles/ROLE_CUSTODIAN.md` + `core/06_BLIND_CUSTODY.md`.
4. Instantiate `2–4` domain-specific **Specialists** using `roles/ROLE_SPECIALIST_TEMPLATE.md` (e.g., Physics/Mechanism, Mathematical/Statistical Modeling, Measurement/Perception, Domain Practitioner/Edge Cases).

### Option C — Add Independent Oversight to an Already-Running Project
Give the existing researcher `START_DIRECTOR.md` alone. It preserves your current codebase and workflow while adding an independent `E6` Research Director.

---

## Verify the Kit (Zero External Dependencies, Python 3.9+)

```bash
python -I -B tools/verify_kit.py
```

Expected output: `ALL KIT CHECKS PASSED` (validates `custody_guard.py`, `e6_check.py`, `calibration.py`, all JSON templates, `E6` boundary templates, and UTF-8/LF hygiene).

---

## Complete Package Map

| Path | Purpose |
|---|---|
| `README.md` | Overview, quick start, and full file map |
| `AGENT_PROMPT.md` | Portable universal researcher instructions (single-agent or lead) |
| `START_DIRECTOR.md` | Portable Independent Research Director setup & `E6` mandate |
| `core/01_EVIDENCE_PRESERVATION.md` | Preserve raw observations, avoid destructive averaging, collision controls |
| `core/02_PERCEPTUAL_SYNTHESIS.md` | Principles 1–7: internal modes vs external sensors, `X` vs `S`, synthesis by constraint/residual/abstention, achievability vs exact limits |
| `core/03_INFERRED_INFORMATION_P8.md` | Principle 8 (`8.1–8.6`): measure first / infer second, explicit provenance, `M=10` adaptive tie-preserving ECE, reversible cut-out |
| `core/04_EXPERIMENTAL_DISCIPLINE.md` | Attribution-before-intervention, 1-factor contrasts, observer parity, plateau allocation, 1-adjustment cap, retired ledger, separate scientific vs custody grades |
| `core/05_GOVERNANCE_AND_E6.md` | `E6` Two-Phase Blind Protocol, `<!-- E6_PHASE2_BOUNDARY -->`, neutral summons/commits, SHA-locked code-before-run, synthetic `--selftest` |
| `core/06_BLIND_CUSTODY.md` | Physical & runtime `sys.addaudithook` isolation, cryptographic seals, one-shot blind retirement (`0 -> 1`), zero-leak checks, blinded human A/B/X & isolated candidate inspection |
| `core/07_LESSONS_APPENDIX.md` | Domain-abstracted failure modes (`#1–#15`) and why each rule in `v11` exists |
| `core/08_PRODUCTION_INTEGRATION.md` | Lab-to-production integration: uncorrupted-observation counterfactuals, proxy retirement, binary retrain trigger, dry-run simulation, anti-override handoffs, retrieval anti-hubness, `ST-9` scale-horizon contracts, causal artifact ordering & programmatic reporting |
| `roles/TEAM_ARCHITECTURE.md` | Operating guide for Single-Agent vs Multi-Role Swarm |
| `roles/ROLE_COORDINATOR.md` | Coordinator / Lead Researcher role specification |
| `roles/ROLE_CUSTODIAN.md` | Blind Data Custodian & Evaluator role specification |
| `roles/ROLE_SPECIALIST_TEMPLATE.md` | Reusable template for domain-specific specialist reviewers |
| `roles/team_roster.template.json` | Copyable team roster schema |
| `templates/PROTOCOL.template.md` | Pre-run study protocol template (with `E6` boundary & prediction locks) |
| `templates/REPORT.template.md` | Two-phase results report template (neutral facts above boundary) |
| `templates/DIRECTOR_LOG.template.md` | Append-only Director Phase 1 (sealed) + Phase 2 (reconciled) log |
| `templates/LEARNINGS.template.md` | Persistent discoveries, counterexamples, errata, and retired hypotheses |
| `templates/HANDOFF.template.md` | Living project snapshot and cross-session handoff template |
| `templates/predictions.template.json` | Machine-checkable prediction schema (`scientific` vs `custody` separate) |
| `tools/custody_guard.py` | Runtime `sys.addaudithook` boundary guard, SHA-256 locker, leak scanner, one-shot blind retirement receipt |
| `tools/e6_check.py` | Verifies `E6` boundary hygiene, neutral pre-boundary text, Phase 1 seal hashes, and prediction ledgers |
| `tools/calibration.py` | Adaptive tie-preserving equal-mass `M=10` ECE, Brier score, and Principle 8 reversible cut-out evaluator |
| `tools/verify_kit.py` | Self-test suite verifying all tools and kit integrity |
