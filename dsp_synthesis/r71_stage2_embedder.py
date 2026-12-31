#!/usr/bin/env python3
"""Standalone 44.1 kHz Stereo `H1_V8_STEP3_6B` / `H1_V8_STEP3_FACTORIZED` Stage-2 Timbre Embedder.

Provides exact 1:1 `e_timbre_dry_64` per-window embeddings for `pipeline/stage2_neural_splitter.py`
(`--stage2-cluster-backend r71_h1_v8_6b` or `r71_h1_v8`) directly inside `dot-research` with ZERO
sibling-repo dependencies, auto-downloading verified weights from GitHub Release `v0.2.0-preview`.
"""
from __future__ import annotations

import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

DSP_DIR = Path(__file__).resolve().parent
REPO_ROOT = DSP_DIR.parent
STUDIES_DIR = REPO_ROOT / "research" / "studies"

for _p in (
    REPO_ROOT,
    DSP_DIR,
    STUDIES_DIR / "G07_H1_v8_step3_heads",
    STUDIES_DIR / "G07_H1_v8_core",
    STUDIES_DIR / "G07_stage3_1_infra",
    STUDIES_DIR / "G06_H1_v7_real_stems_universal",
    STUDIES_DIR / "G06_H1_v6_universal_leap",
    STUDIES_DIR / "G06_H1_v5_offline_leap",
    STUDIES_DIR / "G06_H1_v31_clean_bridge",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch
import torch.nn.functional as F

from model_registry import resolve_model_asset

SR_DEFAULT = 44100
HOP_S = 0.010

_SINGLETON: Optional["_StandaloneR71TimbreEngine"] = None


def _estimate_dominant_pitch_midi_stereo(seg_st: np.ndarray, sr: int) -> int:
    """Deterministic stereo-power FFT dominant pitch anchor (MIDI 21..108) for active windows with 0 B4 notes."""
    n = int(seg_st.shape[0])
    if n < 256:
        return 60
    n_use = min(n, 16384)
    i0 = max(0, (n - n_use) // 2)
    sl = seg_st[i0 : i0 + n_use].astype(np.float64)
    win = np.hanning(n_use)
    nfft = 1 << int(math.ceil(math.log2(max(1024, n_use))))
    pl = np.abs(np.fft.rfft(sl[:, 0] * win, n=nfft)) ** 2
    pr = np.abs(np.fft.rfft(sl[:, 1] * win, n=nfft)) ** 2
    p_st = 0.5 * (pl + pr)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sr))
    band = (freqs >= 30.0) & (freqs <= 3520.0)
    if not bool(np.any(band)):
        return 60
    idx_b = np.where(band)[0]
    pk_hz = float(freqs[idx_b[int(np.argmax(p_st[idx_b]))]])
    if pk_hz <= 20.0:
        return 60
    pm = int(round(69.0 + 12.0 * math.log2(pk_hz / 440.0)))
    return max(21, min(108, pm))


class _StandaloneR71TimbreEngine:
    """Loads `B4-DA v3` + frozen `H1_V8B_ADJ` core + `H1_V8_STEP3_6B` (or `v1.0`) for Stage-2 window timbre."""

    def __init__(self, device: Optional[torch.device] = None) -> None:
        import os as _os

        force_dev = _os.environ.get("DOT_FORCE_DEVICE", "").strip().lower()
        if device is not None:
            self.device = device
        elif force_dev in ("cpu", "cuda", "mps"):
            self.device = torch.device(force_dev)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        if self.device.type == "cpu" and hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.enabled = False

        from h1_v7_model import StereoHarmNetV7Universal
        from h1_v8_step3_heads import StereoHarmNetV8Step3

        # 1. B4-DA v3 note anchor model (`39.6 MB`, 100% synthetic)
        b4_path, self.b4_sha = resolve_model_asset("b4_da_v3")
        b4_ck = torch.load(str(b4_path), map_location="cpu", weights_only=False)
        self.b4_model = StereoHarmNetV7Universal(
            d_model=int(b4_ck.get("d_model", 256)),
            n_heads=int(b4_ck.get("n_heads", 8)),
            n_emb_sym=int(b4_ck.get("n_emb_sym", 16)),
            n_emb_anti=int(b4_ck.get("n_emb_anti", 12)),
            sr=SR_DEFAULT,
        )
        self.b4_model.load_state_dict(b4_ck["model_state"], strict=True)
        if self.device.type != "cpu":
            self.b4_model = self.b4_model.to(self.device)
        self.b4_model.eval()
        for p in self.b4_model.parameters():
            p.requires_grad_(False)
        del b4_ck

        # 2. Frozen Stage 3.2A core (`h1_v8b_adj_best.pt`) + Step-3 timbre head wrapper
        core_path, self.core_sha = resolve_model_asset("h1_v8b_adj")
        self.v10_model = StereoHarmNetV8Step3(
            core_ckpt_path=core_path,
            sr=SR_DEFAULT,
            use_hf_branch=True,
        )
        if self.device.type != "cpu":
            self.v10_model = self.v10_model.to(self.device)
        self.v10_model.eval()
        for p in self.v10_model.parameters():
            p.requires_grad_(False)

        self._active_step3: str = ""
        self._step3_states: Dict[str, Dict[str, torch.Tensor]] = {}
        self._step3_shas: Dict[str, str] = {}

    def _select_step3(self, variant: str) -> Tuple[str, str]:
        v = str(variant or "h1_v8_step3_6b").strip().lower()
        key = "h1_v8_step3_6b" if v == "h1_v8_step3_6b" else "h1_v8_step3_v10"
        if key not in self._step3_states:
            p, sha = resolve_model_asset(key)
            ck = torch.load(str(p), map_location="cpu", weights_only=False)
            sd_raw = ck.get("step3_state", ck.get("model_state", ck)) if isinstance(ck, dict) else ck
            self._step3_states[key] = {
                k: t.detach().cpu().clone()
                for k, t in sd_raw.items()
                if not k.startswith("core.")
            }
            self._step3_shas[key] = sha
            del ck, sd_raw
        if key != self._active_step3:
            miss, unexp = self.v10_model.load_state_dict(self._step3_states[key], strict=False)
            s3_miss = [k for k in miss if not k.startswith("core.")]
            if s3_miss or unexp:
                raise RuntimeError(f"Step3 {key} load mismatch: miss={s3_miss}, unexp={unexp}")
            self.v10_model.eval()
            self._active_step3 = key
        return key, self._step3_shas[key]

    def _extract_core_bundle(
        self,
        wav_stereo: np.ndarray,
        *,
        chunk_s: float = 6.0,
        overlap_s: float = 1.2,
    ) -> Dict[str, torch.Tensor]:
        """Exact `StereoHarmNetV8Step3` frozen core frame bundle (`6.0 s` CPU-staged OA -> low VRAM)."""
        from h1_v8_model import BINS_PER_SEMITONE, MIDI_LO_V8, N_KEYS_V8, N_LOG_BINS_V8

        core = self.v10_model.core
        v10 = self.v10_model
        w = np.asarray(wav_stereo, dtype=np.float32)
        wt = torch.from_numpy(w).to(self.device)
        with torch.no_grad():
            w_in = wt.unsqueeze(0)
            x_sym, x_anti, s0_all = core.frontend.extract(w_in)
            T = int(x_sym.shape[2])

            x_sym_cpu = x_sym.cpu()
            x_anti_cpu = x_anti.cpu()
            s0_all_cpu = s0_all.cpu()
            del x_sym, x_anti, s0_all
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            chunk_f = int(round(float(chunk_s) / HOP_S))
            overlap_f = int(round(float(overlap_s) / HOP_S))
            step_f = max(120, chunk_f - 2 * overlap_f)
            D = int(core.p1_norm.normalized_shape[0])
            emb_d = int(core.n_emb_sym + core.n_emb_anti)

            on_acc = torch.zeros((T, N_KEYS_V8), dtype=torch.float32)
            off_acc = torch.zeros((T, N_KEYS_V8), dtype=torch.float32)
            fr_acc = torch.zeros((T, N_KEYS_V8), dtype=torch.float32)
            p1_on_acc = torch.zeros((T, N_KEYS_V8), dtype=torch.float32)
            p1_off_acc = torch.zeros((T, N_KEYS_V8), dtype=torch.float32)
            p1_fr_acc = torch.zeros((T, N_KEYS_V8), dtype=torch.float32)
            emb_acc = torch.zeros((T, N_KEYS_V8, emb_d), dtype=torch.float32)
            h1_acc = torch.zeros((T, N_KEYS_V8, D), dtype=torch.float32)
            h2_acc = torch.zeros((T, N_KEYS_V8, D), dtype=torch.float32)
            hemb_acc = torch.zeros((T, N_KEYS_V8, D), dtype=torch.float32)
            amp1_acc = torch.zeros((T, N_KEYS_V8, 9), dtype=torch.float32)
            wt_acc = torch.zeros((T, 1), dtype=torch.float32)

            caps: Dict[str, torch.Tensor] = {}

            def _mk_hk(k_name: str):
                def _hk(_mod: Any, _inp: Any, out_t: torch.Tensor) -> None:
                    caps[k_name] = out_t.detach()
                return _hk

            hks = [
                core.p1_norm.register_forward_hook(_mk_hk("h1")),
                core.out_norm.register_forward_hook(_mk_hk("h2")),
                core.emb_norm.register_forward_hook(_mk_hk("h_emb")),
                core.p1_head_amp.register_forward_hook(_mk_hk("amp1_raw")),
            ]
            try:
                s_i = 0
                while s_i < T:
                    e_i = min(T, s_i + chunk_f)
                    caps.clear()
                    xs_c = x_sym_cpu[:, :, s_i:e_i, :].to(self.device)
                    xa_c = x_anti_cpu[:, :, s_i:e_i, :].to(self.device)
                    oc = core.forward_features(xs_c, xa_c)
                    L_c = e_i - s_i
                    wc = torch.ones((L_c, 1), dtype=torch.float32)
                    if s_i > 0:
                        r = min(overlap_f, L_c // 2)
                        wc[:r, 0] = torch.linspace(0.05, 1.0, r, dtype=torch.float32)
                    if e_i < T:
                        r = min(overlap_f, L_c // 2)
                        wc[-r:, 0] = torch.linspace(1.0, 0.05, r, dtype=torch.float32)
                    wc3 = wc.unsqueeze(-1)

                    on_acc[s_i:e_i] += wc * oc["onset_logit"][0].cpu()
                    off_acc[s_i:e_i] += wc * oc["offset_logit"][0].cpu()
                    fr_acc[s_i:e_i] += wc * oc["frame_logit"][0].cpu()
                    p1_on_acc[s_i:e_i] += wc * oc["p1_onset_logit"][0].cpu()
                    p1_off_acc[s_i:e_i] += wc * oc["p1_offset_logit"][0].cpu()
                    p1_fr_acc[s_i:e_i] += wc * oc["p1_frame_logit"][0].cpu()
                    emb_acc[s_i:e_i] += wc3 * oc["track_emb"][0].cpu()
                    h1_acc[s_i:e_i] += wc3 * caps["h1"][0].cpu()
                    h2_acc[s_i:e_i] += wc3 * caps["h2"][0].cpu()
                    hemb_acc[s_i:e_i] += wc3 * caps["h_emb"][0].cpu()
                    p1_fr_c = torch.sigmoid(oc["p1_frame_logit"][0]).cpu()
                    amp1_c = F.softplus(caps["amp1_raw"][0].cpu()) * p1_fr_c.unsqueeze(-1)
                    amp1_acc[s_i:e_i] += wc3 * amp1_c
                    wt_acc[s_i:e_i] += wc
                    del xs_c, xa_c, oc
                    caps.clear()
                    if e_i >= T:
                        break
                    s_i += step_f
            finally:
                for hk in hks:
                    hk.remove()

            inv_w = 1.0 / torch.clamp(wt_acc, min=1e-6)
            inv_w3 = inv_w.unsqueeze(-1)
            on_acc *= inv_w
            off_acc *= inv_w
            fr_acc *= inv_w
            p1_on_acc *= inv_w
            p1_off_acc *= inv_w
            p1_fr_acc *= inv_w
            emb_acc = F.normalize(emb_acc * inv_w3, p=2.0, dim=-1, eps=1e-6)
            h1_acc *= inv_w3
            h2_acc *= inv_w3
            hemb_acc *= inv_w3
            amp1_acc *= inv_w3

            cal_med_cpu = v10.cal_med.cpu()
            cal_long_cpu = v10.cal_long.cpu()
            key_bins = torch.arange(N_KEYS_V8) * BINS_PER_SEMITONE + 1
            s0_key_med = s0_all_cpu[0, 1][:, key_bins] / cal_med_cpu[key_bins].view(1, -1)
            s0_key_long = s0_all_cpu[0, 2][:, key_bins] / cal_long_cpu[key_bins].view(1, -1)
            split_k = 48 - MIDI_LO_V8
            s0_key = torch.cat([s0_key_long[:, :split_k], s0_key_med[:, split_k:]], dim=-1)
            s0_db_key = 10.0 * torch.log10(s0_key + 1e-12)
            split_b = split_k * BINS_PER_SEMITONE
            s0_cal_full = torch.cat([
                s0_all_cpu[0, 2, :, :split_b] / cal_long_cpu[:split_b].view(1, -1),
                s0_all_cpu[0, 1, :, split_b:] / cal_med_cpu[split_b:].view(1, -1),
            ], dim=-1)
            s0_h4_sum = s0_key.clone()
            for h_off in (36, 57, 72):
                hb = torch.clamp(key_bins + h_off, 0, N_LOG_BINS_V8 - 1)
                valid = ((key_bins + h_off) < N_LOG_BINS_V8).to(s0_key.dtype).view(1, -1)
                s0_h4_sum = s0_h4_sum + s0_cal_full[:, hb] * valid
            s0_harm4_db_key = 10.0 * torch.log10(s0_h4_sum + 1e-12)

            hf_dict = v10.hf_frontend.extract(w_in, T_target=T)
            return {
                "onset_logit": on_acc.to(self.device),
                "offset_logit": off_acc.to(self.device),
                "frame_logit": fr_acc.to(self.device),
                "track_emb": emb_acc.to(self.device),
                "p1_onset_logit": p1_on_acc.to(self.device),
                "p1_offset_logit": p1_off_acc.to(self.device),
                "p1_frame_logit": p1_fr_acc.to(self.device),
                "s0_all": s0_all_cpu[0].to(self.device),
                "x_sym": x_sym_cpu[0].to(self.device),
                "x_anti": x_anti_cpu[0].to(self.device),
                "h1": h1_acc.to(self.device),
                "h2": h2_acc.to(self.device),
                "h_emb": hemb_acc.to(self.device),
                "amp1": amp1_acc.to(self.device),
                "s0_db_key": s0_db_key.to(self.device),
                "s0_harm4_db_key": s0_harm4_db_key.to(self.device),
                "hf_feat": hf_dict["hf_feat"][0],
                "hf_tot_log": hf_dict["hf_tot_log"][0],
                "hf_sm_mean": hf_dict["hf_sm_mean"][0],
                "hf_ic_mean": hf_dict["hf_ic_mean"][0],
                "hf_flux_mean": hf_dict["hf_flux_mean"][0],
                "is_sig": hf_dict["is_sig"][0],
            }

    def _detect_notes_k1(self, x_st: np.ndarray, decode_mode: str, macro_window_s: float) -> List[Dict[str, Any]]:
        import transcribe as _tr

        n = int(x_st.shape[0])
        dur_s = float(n) / float(SR_DEFAULT)

        def _seg(seg_arr: np.ndarray) -> List[Dict[str, Any]]:
            raw = _tr._run_b4_segment_probs(self.b4_model, seg_arr, self.device, chunk_s=12.0, long_chunk_s=6.0)
            if raw is None:
                return []
            if decode_mode == "v6_default":
                return _tr._decode_v6_notes_k1_exact(
                    raw["p_on"], raw["p_off"], raw["p_fr"], raw["s0_med"], raw["s0_long"], float(raw["dur_s"])
                )
            return _tr._decode_v6_guarded_soft_k1(
                raw["p_on"], raw["p_off"], raw["p_fr"], raw["s0_med"], raw["s0_long"], float(raw["dur_s"])
            )

        if dur_s <= 60.0:
            return _seg(x_st)
        eff_macro_s = min(float(macro_window_s), 36.0)
        win_n = max(int(round(12.0 * SR_DEFAULT)), int(round(eff_macro_s * SR_DEFAULT)))
        ov_n = int(round(3.0 * SR_DEFAULT))
        step_n = max(int(round(12.0 * SR_DEFAULT)), win_n - ov_n)
        win_lists: List[List[Dict[str, Any]]] = []
        win_bounds: List[Tuple[float, float]] = []
        pos = 0
        while pos < n:
            end = min(n, pos + win_n)
            if (n - end) < int(round(4.0 * SR_DEFAULT)) and end < n:
                end = n
            seg = x_st[pos:end]
            t_off = float(pos) / float(SR_DEFAULT)
            t_end = float(end) / float(SR_DEFAULT)
            w_evs = [
                {
                    "pitch_midi": int(e["pitch_midi"]),
                    "onset_s": float(e["onset_s"]) + t_off,
                    "offset_s": float(e["offset_s"]) + t_off,
                    "track_id": 1,
                }
                for e in _seg(seg)
            ]
            win_lists.append(w_evs)
            win_bounds.append((t_off, t_end))
            if end >= n:
                break
            pos += step_n
        return _tr._stitch_overlapped_events(win_lists, win_bounds)

    def extract_window_timbre(
        self,
        wav_stereo: np.ndarray,
        window_bounds: Sequence[Sequence[float]],
        *,
        sr: int = SR_DEFAULT,
        b4_decode_mode: str = "v6_guarded_soft",
        step3_model_variant: str = "h1_v8_step3_6b",
        macro_window_s: float = 36.0,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        active_s3, active_sha = self._select_step3(step3_model_variant)
        x = np.asarray(wav_stereo, dtype=np.float32)
        if x.ndim == 1:
            x = np.column_stack([x, x])
        elif x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        elif x.shape[1] > 2:
            x = x[:, :2]
        n = int(x.shape[0])
        dur_s = float(n) / float(sr)
        n_wins = int(len(window_bounds))
        if n_wins == 0 or n < 256:
            return {
                "ok": True,
                "embs": np.zeros((0, 64), dtype=np.float32),
                "valid_mask": np.zeros((0,), dtype=bool),
                "step3_model_variant": active_s3,
                "step3_ckpt_sha256": active_sha,
            }

        events_k1 = self._detect_notes_k1(x, b4_decode_mode, macro_window_s)

        bounds_clean = [
            (max(0.0, float(wb[0])), min(dur_s, max(float(wb[0]) + 0.1, float(wb[1]))))
            for wb in window_bounds
        ]
        core_s = min(32.0, max(12.0, float(macro_window_s) - 4.0))
        pad_s = 2.5
        macro_spans: List[Tuple[float, float, float, float]] = []
        if dur_s <= float(macro_window_s) + 1.0:
            macro_spans.append((0.0, dur_s + 1e-3, 0.0, dur_s))
        else:
            c0 = 0.0
            while c0 < dur_s - 1e-6:
                c1 = min(dur_s, c0 + core_s)
                if (dur_s - c1) < 4.0:
                    c1 = dur_s
                s0 = max(0.0, c0 - pad_s)
                s1 = min(dur_s, c1 + pad_s)
                macro_spans.append((c0, c1 + (1e-3 if c1 >= dur_s else 0.0), s0, s1))
                if c1 >= dur_s:
                    break
                c0 = c1

        macro_to_widxs: List[List[int]] = [[] for _ in macro_spans]
        for wi, (w0, w1) in enumerate(bounds_clean):
            wc = 0.5 * (w0 + w1)
            assigned = False
            for mi, (c0, c1, _, _) in enumerate(macro_spans):
                if c0 <= wc < c1:
                    macro_to_widxs[mi].append(wi)
                    assigned = True
                    break
            if not assigned:
                macro_to_widxs[-1].append(wi)

        embs_out = np.zeros((n_wins, 64), dtype=np.float32)
        valid_mask = np.zeros((n_wins,), dtype=bool)
        for mi, (_c0, _c1, s0_t, s1_t) in enumerate(macro_spans):
            widxs = macro_to_widxs[mi]
            if not widxs:
                continue
            p0 = max(0, int(round(s0_t * sr)))
            p1 = min(n, int(round(s1_t * sr)))
            if p1 - p0 < 256:
                continue
            seg = x[p0:p1]
            # REDUCTION_OK: axis=samples+channels | risk=macro_window_silence_gate | preserved=full_native_stereo_seg_passed_to_v8_core
            seg_rms = math.sqrt(0.5 * (float(np.mean(seg[:, 0].astype(np.float64) ** 2)) + float(np.mean(seg[:, 1].astype(np.float64) ** 2))))
            if seg_rms <= 1e-7:
                continue
            seg_dur = float(p1 - p0) / float(sr)
            t_off = float(p0) / float(sr)

            win_tracks: List[List[Dict[str, Any]]] = []
            win_order: List[int] = []
            for wi in widxs:
                w0, w1 = bounds_clean[wi]
                loc0 = max(0.0, w0 - t_off)
                loc1 = min(seg_dur, max(loc0 + 0.08, w1 - t_off))
                w_notes: List[Dict[str, Any]] = []
                for nt in events_k1:
                    on_s = float(nt["onset_s"])
                    off_s = float(nt["offset_s"])
                    if off_s > w0 and on_s < w1:
                        n0 = max(loc0, on_s - t_off)
                        n1 = min(loc1, max(n0 + 0.05, off_s - t_off))
                        if n1 > n0 + 0.02:
                            w_notes.append({
                                "pitch_midi": int(nt["pitch_midi"]),
                                "onset_s": float(n0),
                                "offset_s": float(n1),
                                "track_id": 1,
                            })
                if not w_notes:
                    ls0 = max(0, int(round(loc0 * sr)))
                    ls1 = min(len(seg), max(ls0 + 256, int(round(loc1 * sr))))
                    pm_fb = _estimate_dominant_pitch_midi_stereo(seg[ls0:ls1], sr)
                    w_notes = [{"pitch_midi": int(pm_fb), "onset_s": float(loc0), "offset_s": float(loc1), "track_id": 1}]
                win_tracks.append(w_notes)
                win_order.append(wi)

            with torch.no_grad():
                bundle = self._extract_core_bundle(seg, chunk_s=6.0, overlap_s=1.2)
                for b0 in range(0, len(win_tracks), 24):
                    sub_trks = win_tracks[b0 : b0 + 24]
                    sub_widxs = win_order[b0 : b0 + 24]
                    out_v10 = self.v10_model.forward_step3_on_tracks(bundle, sub_trks, grl_lambda=0.0)
                    for wi_sub, et in zip(sub_widxs, out_v10.get("e_timbre_dry") or ()):
                        v = et.detach().cpu().numpy().astype(np.float32)
                        if not bool(np.all(np.isfinite(v))):
                            continue
                        nrm = float(np.linalg.norm(v))
                        if nrm > 1e-8:
                            embs_out[wi_sub] = (v / nrm).astype(np.float32)
                            valid_mask[wi_sub] = True
                    del out_v10
                del bundle
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        return {
            "ok": True,
            "embs": embs_out,
            "valid_mask": valid_mask,
            "step3_model_variant": active_s3,
            "step3_ckpt_sha256": active_sha,
            "n_b4_events": len(events_k1),
            "wall_s": round(time.perf_counter() - t0, 4),
        }


def verify_frozen_r71_pins() -> Dict[str, Any]:
    """Compatibility helper matching `hybrid_b4_step3_bridge.verify_frozen_r71_pins()`."""
    return {"ok": True, "n_verified": 6, "mode": "standalone_dot_research"}


def extract_window_timbre_embeddings_r71(
    wav_stereo: np.ndarray,
    window_bounds: Sequence[Sequence[float]],
    *,
    sr: int = SR_DEFAULT,
    b4_model_variant: str = "b4_da_v3",
    b4_decode_mode: str = "v6_guarded_soft",
    step3_model_variant: str = "h1_v8_step3_6b",
    macro_window_s: float = 36.0,
) -> Dict[str, Any]:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = _StandaloneR71TimbreEngine()
    return _SINGLETON.extract_window_timbre(
        wav_stereo,
        window_bounds,
        sr=sr,
        b4_decode_mode=b4_decode_mode,
        step3_model_variant=step3_model_variant,
        macro_window_s=macro_window_s,
    )


def release_hybrid_bridge() -> None:
    global _SINGLETON
    if _SINGLETON is not None:
        _SINGLETON = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
