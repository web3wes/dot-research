# Team Architecture · Single-Agent & Multi-Agent Swarm Operating Modes

This methodology scales cleanly from **1 autonomous agent** up to a **persistent multi-role research team**. Choose the lightest setup that protects scientific integrity for your problem.

---

## Mode 1 — Single Autonomous Researcher (Lightweight / Early Exploration)
- **Active roles:** `1` agent running `AGENT_PROMPT.md` + `core/01–07`.
- **Oversight fallback:** Perform an explicitly labeled self-review pass at every protocol lock and report gate using `START_DIRECTOR.md §2` + `tools/e6_check.py`. Disclose shared assumptions clearly and never claim independent replication.
- **When to upgrade to Mode 2:** As soon as you have real data splits, expensive compute runs, or recurring subtle tradeoffs where confirmation bias or leakage would invalidate conclusions.

---

## Mode 2 — Core Oversight Triad (Medium Stakes)
1. **Coordinator (Lead Researcher):** Owns execution, protocols, code, reports, `HANDOFF.md`, `LEARNINGS.md`.
2. **Independent Research Director (`START_DIRECTOR.md`):** Separate context, read-only on project files, writes **only** to `DIRECTOR_LOG.md`, executes `E6` Two-Phase Blind Reviews (`core/05`).
3. **Data Custodian (`ROLE_CUSTODIAN.md`):** Sole steward of blind/private splits, runtime audit hooks, cryptographic seals, zero-leak scans, and independent recount receipts (`core/06`).

---

## Mode 3 — Full Interdisciplinary Swarm (High Stakes / Hard Inverse Problems)
Keep the **Core Oversight Triad** verbatim, and add **`2–4` domain-specific Specialists** instantiated from `roles/ROLE_SPECIALIST_TEMPLATE.md`.

### How to Choose Your Domain Specialists
Pick orthogonal lenses so no single disciplinary blind spot dominates:

| Archetype | Core Lens | Example Domains (ML / Bio / Robotics / Finance / Systems) |
|---|---|---|
| **Specialist 1 — Mechanism / First-Principles** | Underlying physical, causal, or generative laws | Physics/Acoustics, Molecular Biology, Rigid-Body Dynamics, Microstructure |
| **Specialist 2 — Mathematical / Statistical Modeling** | Estimators, identifiability, invariances, calibration, uncertainty | Applied Math, Bayesian Stats, Optimization, Econometrics |
| **Specialist 3 — Measurement / Perception / Signal** | Sensors, representations, aliasing, SNR, observability limits | Signal Processing, Psychophysics, Assay/Instrumentation, Observability |
| **Specialist 4 — Domain Practitioner / Edge Cases** | Real-world failure modes, counterexamples, usability, human standards | Clinician, Control Engineer, Security Red-Teamer, End-User Expert |

### Strict Communication Rules in Multi-Agent Mode
1. **Parallel Read-Only Audits:** Specialists and the Custodian audit protocols, code, and reports **strictly read-only** (`0` edits to researcher files) and independently verify numbers and `--selftest` runs.
2. **Director Isolation (`E6`):** Never tag or summon `@director` inside specialist audit messages. Wait until all specialists + Custodian reach `0` blockers & `CUSTODY CLEAR`, commit & push with an `E6`-neutral commit subject, and then send a strictly neutral summons listing only primary paths, SHAs, and the message range to open *after* Phase 1 seal.
3. **Shared Resource Locking:** When multiple agents or sessions share compute (CPU/GPU), reserve and release slots cleanly via a single lock file and restore it verbatim on exit.
