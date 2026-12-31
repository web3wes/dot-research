#!/usr/bin/env python3
"""1-Factor Real-Signal A/B Verification for Fix B (Physics-Gated Matched-Note Resonant Formant Filter)."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

DOT_ROOT = Path(__file__).resolve().parents[4]
ASS_ROOT = DOT_ROOT / "agent-sound-search"
SMP_ROOT = DOT_ROOT / "soul-midi-pipeline"
PY = r"<PYTHON_VENV>/python"
RH = str(ASS_ROOT / "render_handoff.py")
HOST_URL = "http://127.0.0.1:8767"

HO_G = str(SMP_ROOT / "handoff_the_internet_girl_macro4")
REC_G = str(ASS_ROOT / "auditions_the_internet_girl_multivoice_v74" / "auto_matched_recipe.json")
WK_G = str(ASS_ROOT / ".work_g08_ab_girl")
OUT_G = str(ASS_ROOT / "auditions_the_internet_girl_multivoice_v74")

HO_NF = str(SMP_ROOT / "handoff_not_fair_real_v6")
REC_NF = str(ASS_ROOT / "songs" / "recipes" / "not_fair_real.json")
WK_NF = str(ASS_ROOT / ".work_g08_ab_notfair")
OUT_NF = str(ASS_ROOT / "auditions_not_fair_real_v9")

RUNS = [
    (
        "#B1: GIRL 09_other_lead_hook [FixB Target: Harmon-Muted Horn - MUST ENGAGE]",
        [
            "--handoff", HO_G, "--recipe", REC_G, "--work", WK_G, "--out", OUT_G,
            "--simulate-stem", "09_other_lead_hook",
            "--sim-bounce-vst",
            "--sim-patch", r"C:\ProgramData\Surge XT\patches_factory\Brass\Synth Brass 1.fxp",
            "--live-host", HOST_URL,
            "--melodic-midi-source", "b4_hygiene",
            "--b4-model", "b4_sepfree_6b",
            "--b4-decode-mode", "v6_survival_bond",
            "--lock-patches",
        ],
    ),
    (
        "#B2: GIRL 10_other_warm_pad [FixB NEGATIVE CTRL: Warm Pad - MUST BYPASS 0.0 dB]",
        [
            "--handoff", HO_G, "--recipe", REC_G, "--work", WK_G, "--out", OUT_G,
            "--simulate-stem", "10_other_warm_pad",
            "--sim-bounce-vst",
            "--sim-patch", r"C:\ProgramData\Surge XT\patches_factory\Polysynths\Juno-60 Strings.fxp",
            "--live-host", HOST_URL,
            "--melodic-midi-source", "b4_hygiene",
            "--b4-model", "b4_sepfree_6b",
            "--b4-decode-mode", "v6_survival_bond",
            "--lock-patches",
        ],
    ),
    (
        "#B3: NOT_FAIR 07_piano_rhodes_ep [FixB NEGATIVE CTRL: +41.6ct Rhodes - MUST BYPASS 0.0 dB]",
        [
            "--handoff", HO_NF, "--recipe", REC_NF, "--work", WK_NF, "--out", OUT_NF,
            "--simulate-stem", "07_piano_rhodes_ep",
            "--sim-bounce-vst",
            "--live-host", HOST_URL,
            "--melodic-midi-source", "b4_hygiene",
            "--b4-model", "b4_sepfree_6b",
            "--b4-decode-mode", "v6_survival_bond",
            "--lock-patches",
        ],
    ),
]


def main() -> int:
    t0 = time.perf_counter()
    for label, args in RUNS:
        print(f"\n================ {label} ================", flush=True)
        ts = time.perf_counter()
        rc = subprocess.call([PY, "-u", "-B", RH, *args], cwd=str(DOT_ROOT))
        print(f"[BATCH] {label} -> rc={rc} ({time.perf_counter() - ts:.1f}s)", flush=True)
        if rc != 0:
            return rc
    print(f"\nALL {len(RUNS)} FIX-B SIMS DONE in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
