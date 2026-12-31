"""Quick read-only check of Fix A STFT _pitch_stats on Girl 09 + Fix B formant deconv on Girl 09/10 & NotFair 07."""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf

REPO = Path(r"<DOT_WORKSPACE>")
sys.path.insert(0, str(REPO / "agent-sound-search"))

import audio_midi_pro as amp
import surge_wavetable_creator as swc

SMP = REPO / "soul-midi-pipeline"

def main() -> None:
    # 1. Inspect exact STFT _pitch_stats (16384-pt zero-padded, win_len=4096, hop=1102) on Girl 09 A4 notes
    x9, sr = sf.read(str(SMP / "handoff_the_internet_girl_macro4/stems_wet/09_other_lead_hook.wav"), dtype="float32", always_2d=True)
    x9_25 = x9[: int(25.0 * sr)]
    a4_ref_hz = 437.72
    sr_eff = float(sr)
    n_fft, win_len, hop = 16384, 4096, max(128, int(round(0.025 * sr_eff)))
    freqs, _, ml = amp._stft_mag_band_f32(x9_25[:, 0], sr, win_len=win_len, hop=hop, n_fft=n_fft, f_max_hz=6000.0)
    _, _, mr = amp._stft_mag_band_f32(x9_25[:, 1], sr, win_len=win_len, hop=hop, n_fft=n_fft, f_max_hz=6000.0)
    pow_st = 0.5 * (ml * ml + mr * mr)
    df = float(freqs[1] - freqs[0])
    dt = float(hop) / sr_eff
    c_lo, c_hi = 2.0 ** (-38.0 / 1200.0), 2.0 ** (+38.0 / 1200.0)
    sb_out_lo, sb_in_lo = 2.0 ** (-2.6 / 12.0), 2.0 ** (-0.80 / 12.0)
    sb_in_hi, sb_out_hi = 2.0 ** (+0.80 / 12.0), 2.0 ** (+2.6 / 12.0)

    def pstats(p: int, t0: float, t1: float) -> tuple[float, float]:
        f0 = a4_ref_hz * (2.0 ** ((p - 69.0) / 12.0))
        b0 = max(1, int(math.floor((f0 * c_lo) / df)))
        b1 = min(len(freqs) - 1, int(math.ceil((f0 * c_hi) / df)))
        e_sig = np.max(pow_st[b0 : b1 + 1, :], axis=0)
        sl0, sl1 = max(1, int(math.floor((f0 * sb_out_lo) / df))), min(len(freqs) - 1, int(math.floor((f0 * sb_in_lo) / df)))
        sr0, sr1 = max(1, int(math.ceil((f0 * sb_in_hi) / df))), min(len(freqs) - 1, int(math.ceil((f0 * sb_out_hi) / df)))
        sb = np.concatenate([pow_st[sl0 : sl1 + 1, :], pow_st[sr0 : sr1 + 1, :]], axis=0)
        e_bg = np.percentile(sb, 35, axis=0)
        fa = int(np.clip(math.floor(t0 / dt), 0, pow_st.shape[1] - 1))
        fb = int(np.clip(math.ceil(t1 / dt) + 1, fa + 1, pow_st.shape[1]))
        db = float(np.percentile(10.0 * np.log10(np.maximum(e_sig[fa:fb], 1e-16)), 75))
        snr = float(np.percentile(10.0 * np.log10(np.maximum(e_sig[fa:fb], 1e-16) / np.maximum(e_bg[fa:fb], 1e-16)), 75))
        return db, snr

    print("=== GIRL 09 A4 EXACT _stft_mag_band_f32 (16384/4096) ===")
    for st, en in [(4.31, 4.69), (6.56, 7.12), (7.31, 7.69), (9.94, 10.12), (10.31, 10.47)]:
        be = min(en, st + 0.45)
        d1, s1 = pstats(69, st, be)
        d2, s2 = pstats(81, st, be)
        d3, s3 = pstats(88, st, be)
        print(f"  A4 [{st:5.2f}-{en:5.2f}s]: H1={d1:6.1f}(snr={s1:4.1f}) H2={d2:6.1f}(snr={s2:4.1f}, +{d2-d1:4.1f}) H3={d3:6.1f}(snr={s3:4.1f}, +{d3-d1:4.1f} vs H1, {d3-d2:+5.1f} vs H2)")

    # Print Girl_09_DRY H_curve
    ns9 = amp.parse_midi_notes(SMP / "handoff_the_internet_girl_macro4/midi/tracks/04_other_lead_hook.mid")[0]
    x9d, _ = sf.read(str(SMP / "handoff_the_internet_girl_macro4/stems_dry/09_other_lead_hook.wav"), dtype="float32", always_2d=True)
    fd9 = swc.estimate_multipitch_source_filter_formant(x9d, ns9, sr=sr)
    print("  Girl_09_DRY H_curve:", list(zip(fd9["f_knots_hz"], fd9["h_formant_db"])), "peak_hz=", fd9.get("formant_peak_hz"))

    # 2. Check Fix B (`estimate_multipitch_source_filter_formant` & `create_surge_wavetable_patch_from_stem`)
    print("\n=== FIX B: SOURCE-FILTER DECONVOLUTION ===")
    for lbl, wrel, mrel in [
        ("Girl_09_DRY", "handoff_the_internet_girl_macro4/stems_dry/09_other_lead_hook.wav", "handoff_the_internet_girl_macro4/midi/tracks/04_other_lead_hook.mid"),
        ("Girl_09_WET", "handoff_the_internet_girl_macro4/stems_wet/09_other_lead_hook.wav", "handoff_the_internet_girl_macro4/midi/tracks/04_other_lead_hook.mid"),
        ("Girl_10_DRY", "handoff_the_internet_girl_macro4/stems_dry/10_other_warm_pad.wav", "handoff_the_internet_girl_macro4/midi/tracks/05_other_warm_pad.mid"),
        ("NotFair_07_DRY_CTRL", "handoff_not_fair_real_v6/stems_dry/07_piano_rhodes_ep.wav", "handoff_not_fair_real_v6/midi/tracks/04_piano_rhodes_ep.mid"),
    ]:
        x, sri = sf.read(str(SMP / wrel), dtype="float32", always_2d=True)
        ns = amp.parse_midi_notes(SMP / mrel)[0]
        fd = swc.estimate_multipitch_source_filter_formant(x, ns, sr=sri)
        print(f"  {lbl:20s}: engaged={fd['engaged']} mode={fd['mode']:18s} n_p={fd['n_pitches']:2d} n_n={fd['n_notes']:3d} "
              f"improv_p50={fd['val_improv_p50_pct']:+5.1f}% span={fd['formant_span_db']:4.1f}dB "
              f"hpf={fd['hpf_hz']:5.1f}Hz lpf={fd['lpf_hz']:6.1f}Hz")
        if lbl == "Girl_09_DRY":
            with tempfile.TemporaryDirectory() as td:
                meta = swc.create_surge_wavetable_patch_from_stem(x, ns, Path(td) / "g09_test.fxp", sr=sri, patch_name="G09_Test")
                raw_fxp = (Path(td) / "g09_test.fxp").read_bytes()
                import re
                xml_s = raw_fxp[raw_fxp.find(b"<patch"):raw_fxp.find(b"</patch>") + 8].decode("utf-8", errors="ignore")
                tags = ["a_filter1_type", "a_filter1_cutoff", "a_filter1_keytrack", "a_filter2_type", "a_filter2_cutoff", "a_filter2_keytrack"]
                kv = {tg: (re.search(rf'<{tg}\b[^>]*value="([^"]+)"', xml_s).group(1) if re.search(rf'<{tg}\b[^>]*value="([^"]+)"', xml_s) else "NA") for tg in tags}
                print(f"    G09 WT meta: bytes={meta['bytes']} frames_used={meta['wt_info'].get('frames_measured')} xml={kv}")

    # 3. Protected Rhodes controls: ensure Fix A + Fix C cause ZERO regression on NotFair 07 & Lady 06!
    print("\n=== PROTECTED CONTROLS (Fix A + Fix C) ===")
    for lbl, wrel, mrel in [
        ("NotFair_07_rhodes", "handoff_not_fair_real_v6/stems_wet/07_piano_rhodes_ep.wav", "handoff_not_fair_real_v6/midi/tracks/04_piano_rhodes_ep.mid"),
        ("Lady_06_rhodes", "handoff_d_angelo_lady_v5/stems_wet/06_piano_rhodes.wav", "handoff_d_angelo_lady_v5/midi/tracks/03_piano_rhodes.mid"),
    ]:
        wp, mp = SMP / wrel, SMP / mrel
        if not wp.is_file() or not mp.is_file():
            print(f"  {lbl}: skipped (missing file)")
            continue
        xc, src = sf.read(str(wp), dtype="float32", always_2d=True)
        nc = amp.parse_midi_notes(mp)[0]
        kc, stc = amp.prune_acoustic_midi_ghosts(nc, xc, sr=src, is_bass=False)
        print(f"  {lbl:20s}: {len(nc)} -> {len(kc)} | sub={stc['pruned_subharmonic']} ovt={stc['pruned_overtone']} m2p={stc['pruned_m2_ghost']} m2t={stc['trimmed_m2']} df0={stc['pruned_dead_f0']}")

if __name__ == "__main__":
    main()
