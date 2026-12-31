#!/usr/bin/env python3
"""1-Factor Real-Signal A/B Verification for Fix A (Common-Mode MIDI Pitch-Bend / Vibrato Extractor)."""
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

HO_OT = str(SMP_ROOT / "handoff_ordinary_toro_v6")
REC_OT = str(ASS_ROOT / "songs" / "recipes" / "ordinary_toro.json")
WK_OT = str(ASS_ROOT / ".work_g08_ab_ordtoro")
OUT_OT = str(ASS_ROOT / "auditions_ordinary_toro_unified")

RUNS = [
    (
        "#A1: GIRL 10_other_warm_pad [v6_survival_bond + Fix3a + FixA_PitchBend]",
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
        "#A2: GIRL 09_other_lead_hook [v6_survival_bond + Fix3a + FixA_PitchBend]",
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
        "#A3: ORD_TORO 06_piano_acoustic_keys [FixA NEGATIVE CTRL - MUST EMIT 0 BENDS]",
        [
            "--handoff", HO_OT, "--recipe", REC_OT, "--work", WK_OT, "--out", OUT_OT,
            "--simulate-stem", "06_piano_acoustic_keys",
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
    print(f"\nALL {len(RUNS)} FIX-A SIMS DONE in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
