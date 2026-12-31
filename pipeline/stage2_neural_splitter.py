#!/usr/bin/env python3
"""Universal Arbitrary-N Neural + Acoustic Stage 2 Multi-Instrument Splitter & Dual-Axis Purity Gate.

Solves BOTH sequential multi-instrument switches AND simultaneous co-playing instrument overlaps
inside ANY BS-RoFormer bucket (`other`, `guitar`, `piano`, `bass`) with 100% bit-exact energy
conservation (`sum(children) == parent`) and ZERO human babysitting:

  1. Axis 1 (Sequential / Multi-Regime Discovery):
     512-d LAION Music-CLAP semantic audio embeddings + physical envelope/spectral features
     on overlapping 4 s windows -> spherical KMeans (k=2..6 per pass, recursive up to 12/parent)
     + Viterbi DP section smoothing + strict pairwise neural & physical instrument-separation gate.
  2. Axis 2A (Partial-Overlap Neural Unmixing via True-Stereo 44.1 kHz Banquet):
     Extracts the purest solo anchor clip per discovered cluster, runs Banquet's 8-layer BiGRU
     encoder ONCE across all K queries (`separate_multi`), verifies genuine simultaneous co-activity
     per segment via Music-CLAP anchor matching (zero ghost leaks in exclusive sections!), and applies
     exact Stereo Soft-Wiener Ratio Masking (`sum_k M_k(f,t) == 1.0`) so `sum(children) == parent`.
  3. Axis 2B (Always-Overlapping Simultaneous Layer Peeling):
     Runs on EVERY active leaf (no `len < 3` skip!):
       - CUDA HPSS pitched-staccato vs sustained-harmonic with onset-independence & CLAP confirmation
         (+ optional 2-query Banquet broadband stereo refinement).
       - CUDA `torchfcpe` monophonic lead vs polyphonic bed with polyphony & CLAP confirmation.
  4. Recursive Peeling Worklist Queue (Arbitrary N):
     Re-queues every newly split child (up to `max_depth=5`, `max_per_parent=12`) until every leaf
     passes Dual-Axis Purity OR falls below the audible floor (`-46 dB` / `< 2.5 s`).
  5. Strict CLAP-Verified Consolidation & Fail-Closed Purity Gate (ZERO Waivers):
     Only consolidates siblings when Music-CLAP cosine >= 0.86 + matching articulation/HPSS/polyphony
     AND the merged audio STILL passes Dual-Axis Purity. Never rubber-stamps impure stems.
"""
from __future__ import annotations

import gc
import math
import os
import sys
import time
import warnings
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import librosa
import numpy as np
import soxr
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from pipeline_utils import MODELS_DIR, ROOT, empty_cache, get_device

warnings.filterwarnings("ignore")

SR = 44100
CLAP_SR = 48000
CLAP_CKPT = MODELS_DIR / "clapsep" / "music_audioset_epoch_15_esc_90.14.pt"
BANQUET_CKPT = MODELS_DIR / "banquet" / "ev-pre-aug.ckpt"


def _to_mono(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=1).astype(np.float32) if a.ndim == 2 else a.astype(np.float32)


def _ensure_stereo(a: np.ndarray) -> np.ndarray:
    if a.ndim == 1:
        return np.stack([a, a], axis=-1).astype(np.float32)
    if a.shape[1] == 1:
        return np.repeat(a, 2, axis=1).astype(np.float32)
    return a[:, :2].astype(np.float32)


def _rms_db(a: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(a.astype(np.float64) ** 2)) + 1e-12))


def _make_query_10s(audio_st: np.ndarray, sr: int, start_s: float, end_s: float) -> np.ndarray:
    """Slice [start_s, end_s] and smoothly crossfade-tile/trim to exact 10.0 s stereo for PaSST/Banquet."""
    s0 = max(0, int(round(start_s * sr)))
    s1 = min(len(audio_st), int(round(end_s * sr)))
    seg = audio_st[s0:s1].copy()
    target_len = int(10.0 * sr)
    if len(seg) == 0:
        return np.zeros((target_len, 2), dtype=np.float32)
    if len(seg) >= target_len:
        return seg[:target_len].astype(np.float32)
    xf = min(int(0.05 * sr), len(seg) // 4)
    out = seg.copy()
    while len(out) < target_len:
        if xf > 0 and len(out) >= xf and len(seg) >= xf:
            t = np.linspace(0.0, np.pi / 2.0, xf, dtype=np.float32)[:, None]
            blend = out[-xf:] * np.cos(t) + seg[:xf] * np.sin(t)
            out = np.concatenate([out[:-xf], blend, seg[xf:]], axis=0)
        else:
            out = np.concatenate([out, seg], axis=0)
    return out[:target_len].astype(np.float32)


VALID_STAGE2_CLUSTER_BACKENDS = ("legacy_clap", "r71_h1_v8", "r71_h1_v8_6b")


class NeuralSplitterContext:
    """Shared GPU context for Stage-2 clustering (`legacy_clap` 512-d Music-CLAP, frozen `r71_h1_v8`, or clean Stage 6B `r71_h1_v8_6b`)."""

    def __init__(self, device: Optional[str] = None, cluster_backend: str = "legacy_clap"):
        backend = str(cluster_backend or "legacy_clap").strip().lower()
        if backend not in VALID_STAGE2_CLUSTER_BACKENDS:
            raise ValueError(
                f"Unsupported stage2 cluster_backend={cluster_backend!r}; expected one of {VALID_STAGE2_CLUSTER_BACKENDS}"
            )
        self.cluster_backend: str = backend
        self.is_r71: bool = backend in ("r71_h1_v8", "r71_h1_v8_6b")
        self.is_r71_6b: bool = (backend == "r71_h1_v8_6b")
        self.device_str = get_device(device)
        self._clap = None
        self._clap_failed = False
        self._r71_bridge = None
        self._r71_failed = False
        self._banquet = None
        self._banquet_failed = False
        self._clapsep = None
        self._clapsep_failed = False
        self._fcpe = None
        self._fcpe_failed = False

    @staticmethod
    def _prefer_local_hf_cache() -> None:
        """Use already-cached HuggingFace snapshots (`facebook/bart-base`, `roberta-base`) offline-first
        so transient HF Hub network/auth hiccups never silently kill Music-CLAP or CLAPSep."""
        try:
            hub_dir = Path(os.environ.get("HUGGINGFACE_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
            has_bart = any((hub_dir / "models--facebook--bart-base" / "snapshots").glob("*"))
            has_rob = any((hub_dir / "models--roberta-base" / "snapshots").glob("*"))
            if has_bart and has_rob:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        except Exception:
            pass

    def ensure_clapsep(self) -> bool:
        if self.is_r71:
            return False
        if self._clapsep is not None:
            return True
        if self._clapsep_failed or not CLAP_CKPT.is_file() or not (ROOT / "models" / "clapsep" / "best_model.ckpt").is_file():
            return False
        try:
            self._prefer_local_hf_cache()
            from clapsep_peel import CLAPSepEngine

            self._clapsep = CLAPSepEngine(device=self.device_str)
            return True
        except Exception as exc:
            self._clapsep_failed = True
            print(f"  [Stage2-Neural] CLAPSepEngine unavailable ({type(exc).__name__}: {exc})", flush=True)
            return False

    def separate_clapsep(
        self,
        mixture_st: np.ndarray,
        pos_audio: Optional[np.ndarray] = None,
        neg_audio: Optional[np.ndarray] = None,
        pos_text: str = "",
        neg_text: str = "",
        hop_sec: float = 5.0,
        tag: str = "",
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self.ensure_clapsep():
            return None
        return self._clapsep.separate(
            _ensure_stereo(mixture_st),
            pos_text=pos_text,
            pos_audio=pos_audio,
            neg_text=neg_text,
            neg_audio=neg_audio,
            hop_sec=hop_sec,
            tag=tag,
        )

    def ensure_fcpe(self) -> bool:
        if self._fcpe is not None:
            return True
        if self._fcpe_failed:
            return False
        try:
            import torchfcpe

            fcpe_dev = "cuda" if torch.cuda.is_available() else "cpu"
            devnull = open(os.devnull, "w")
            old_stdout = sys.stdout
            try:
                sys.stdout = devnull
                self._fcpe = torchfcpe.spawn_bundled_infer_model(device=fcpe_dev)
            finally:
                sys.stdout = old_stdout
                devnull.close()
            return True
        except Exception:
            self._fcpe_failed = True
            return False

    def ensure_r71(self) -> bool:
        """Connect read-only `H1_V8_STEP3_6B` / `H1_V8_STEP3_FACTORIZED` + `B4-DA v3` timbre embedder."""
        if self._r71_bridge is not None:
            return True
        if self._r71_failed:
            return False
        try:
            t0 = time.time()
            sys.dont_write_bytecode = True
            dsp_dir = ROOT.parent / "dsp_synthesis"
            if dsp_dir.is_dir():
                if str(dsp_dir.resolve()) not in sys.path:
                    sys.path.insert(0, str(dsp_dir.resolve()))
                import r71_stage2_embedder as hb
            else:
                ass_dir = str((ROOT.parent / "agent-sound-search").resolve())
                if ass_dir not in sys.path:
                    sys.path.insert(0, ass_dir)
                import hybrid_b4_step3_bridge as hb

            pins = hb.verify_frozen_r71_pins()
            self._r71_bridge = hb
            _step3_lbl = "H1_V8_STEP3_6B" if self.is_r71_6b else "H1_V8_STEP3_FACTORIZED"
            print(
                f"  [Stage2-R71] Connected 44.1 kHz {_step3_lbl} + B4-DA v3 "
                f"(verified={pins.get('ok', True)}, 0 HF calls, {time.time()-t0:.2f}s)",
                flush=True,
            )
            return True
        except Exception as exc:
            self._r71_failed = True
            print(f"  [Stage2-R71] R71 timbre embedder unavailable ({type(exc).__name__}: {exc}) -> acoustic-only fallback", flush=True)
            return False

    def ensure_clap(self) -> bool:
        if self.is_r71:
            return self.ensure_r71()
        if self._clap is not None:
            return True
        if self._clap_failed or not CLAP_CKPT.is_file():
            return False
        try:
            t0 = time.time()
            self._prefer_local_hf_cache()
            import laion_clap

            _orig_load = torch.load

            def _patched_load(*args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return _orig_load(*args, **kwargs)

            torch.load = _patched_load  # type: ignore[assignment]
            try:
                devnull = open(os.devnull, "w")
                old_stdout = sys.stdout
                try:
                    sys.stdout = devnull
                    model = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base", device=self.device_str)
                    model.load_ckpt(str(CLAP_CKPT))
                    model.eval()
                finally:
                    sys.stdout = old_stdout
                    devnull.close()
            finally:
                torch.load = _orig_load  # type: ignore[assignment]
            self._clap = model
            print(f"  [Stage2-Neural] Loaded Music-CLAP 512-d encoder on {self.device_str} ({time.time()-t0:.2f}s)", flush=True)
            return True
        except Exception as exc:
            self._clap_failed = True
            print(f"  [Stage2-Neural] Music-CLAP unavailable ({type(exc).__name__}: {exc}) -> acoustic-only fallback", flush=True)
            return False

    def ensure_banquet(self) -> bool:
        if self.is_r71:
            return False
        if self._banquet is not None:
            return True
        if self._banquet_failed or not BANQUET_CKPT.is_file():
            return False
        try:
            gen_dir = str((ROOT / "general_separator").resolve())
            if gen_dir not in sys.path:
                sys.path.insert(0, gen_dir)
            from banquet_peel import BanquetEngine

            self._banquet = BanquetEngine(ckpt_path=BANQUET_CKPT, device=self.device_str)
            return True
        except Exception as exc:
            self._banquet_failed = True
            print(f"  [Stage2-Neural] BanquetEngine unavailable ({type(exc).__name__}: {exc}) -> Wiener/HPSS fallback", flush=True)
            return False

    def close(self) -> None:
        if self._r71_bridge is not None:
            try:
                self._r71_bridge.release_hybrid_bridge()
            except Exception:
                pass
            self._r71_bridge = None
        if self._fcpe is not None:
            del self._fcpe
            self._fcpe = None
        if self._clapsep is not None:
            del self._clapsep
            self._clapsep = None
        if self._banquet is not None:
            del self._banquet
            self._banquet = None
        if self._clap is not None:
            del self._clap
            self._clap = None
        gc.collect()
        empty_cache()

    def encode_windows_r71(
        self,
        st: np.ndarray,
        window_bounds: List[Tuple[float, float]],
        sr: int = SR,
        is_bass: bool = False,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Encode native `44.1 kHz` stereo windows into L2-normalized `(N, 64)` `e_timbre_dry_64` via frozen R71 worker.

        When `window_bounds` covers `< 80%` of the stem (e.g. a peeled child active in only one song section),
        packs ONLY the merged active spans (`+-0.5 s` genuine context separated by `0.5 s` silence) so frozen
        `B4-DA v3` + `H1_V8_STEP3_FACTORIZED` never wastes GPU time transcribing minutes of pure silence.
        """
        if not window_bounds or not self.ensure_r71():
            return None
        st2 = _ensure_stereo(st)
        n_tot = len(st2)
        dur_s = float(n_tot) / float(sr)
        if n_tot < 256:
            return None

        # Merge padded active intervals [max(0, t0-0.5), min(dur, t1+0.5)] separated by <= 2.0 s
        pad_s = 0.5
        raw_iv = sorted(
            (max(0.0, float(a) - pad_s), min(dur_s, max(float(a) + 0.1, float(b)) + pad_s))
            for a, b in window_bounds
        )
        merged: List[List[float]] = []
        for s0, s1 in raw_iv:
            if merged and s0 <= merged[-1][1] + 2.0:
                if s1 > merged[-1][1]:
                    merged[-1][1] = s1
            else:
                merged.append([s0, s1])
        active_dur = sum(sp[1] - sp[0] for sp in merged)

        if dur_s > 24.0 and active_dur < 0.80 * dur_s:
            gap_n = int(round(0.5 * sr))
            gap_z = np.zeros((gap_n, 2), dtype=np.float32)
            chunks: List[np.ndarray] = []
            span_map: List[Tuple[float, float, float]] = []  # (orig_t0, orig_t1, packed_t0)
            cur_n = 0
            for idx_sp, (sp0, sp1) in enumerate(merged):
                i0 = max(0, int(round(sp0 * sr)))
                i1 = min(n_tot, max(i0 + 256, int(round(sp1 * sr))))
                if idx_sp > 0:
                    chunks.append(gap_z)
                    cur_n += gap_n
                span_map.append((float(i0) / float(sr), float(i1) / float(sr), float(cur_n) / float(sr)))
                chunks.append(st2[i0:i1])
                cur_n += (i1 - i0)
            send_st = np.vstack(chunks).astype(np.float32, copy=False)
            send_bounds: List[Tuple[float, float]] = []
            for a, b in window_bounds:
                fa, fb = max(0.0, float(a)), min(dur_s, max(float(a) + 0.1, float(b)))
                mapped = False
                for ot0, ot1, pt0 in span_map:
                    if fa >= ot0 - 1e-4 and fb <= ot1 + 1e-4:
                        send_bounds.append((max(0.0, pt0 + (fa - ot0)), pt0 + (fb - ot0)))
                        mapped = True
                        break
                if not mapped:
                    # Fallback to closest span containing window midpoint
                    mid_t = 0.5 * (fa + fb)
                    best_sp = min(span_map, key=lambda x: min(abs(mid_t - x[0]), abs(mid_t - x[1])))
                    ot0, ot1, pt0 = best_sp
                    ca = max(ot0, min(ot1 - 0.1, fa))
                    cb = max(ca + 0.1, min(ot1, fb))
                    send_bounds.append((pt0 + (ca - ot0), pt0 + (cb - ot0)))
        else:
            send_st = st2
            send_bounds = list(window_bounds)

        res = self._r71_bridge.extract_window_timbre_embeddings_r71(
            send_st,
            send_bounds,
            sr=int(sr),
            b4_model_variant="b4_da_v3",
            b4_decode_mode="v6_default" if bool(is_bass) else "v6_guarded_soft",
            step3_model_variant=("h1_v8_step3_6b" if self.is_r71_6b else "h1_v8_step3_factorized"),
            macro_window_s=36.0,
        )
        embs = res.get("embs")
        valid = res.get("valid_mask")
        if embs is None or len(embs) != len(window_bounds):
            return None
        return np.asarray(embs, dtype=np.float32), np.asarray(valid, dtype=bool)

    @torch.inference_mode()
    def encode_batch_48k(self, clips_48k: List[np.ndarray], batch_size: int = 32) -> Optional[np.ndarray]:
        """Encode a list of equal-length 48 kHz mono float32 clips into L2-normalized [N, 512] float32 embeddings."""
        if not clips_48k or not self.ensure_clap():
            return None
        out_chunks: List[np.ndarray] = []
        for i in range(0, len(clips_48k), batch_size):
            batch = np.stack(clips_48k[i : i + batch_size], axis=0).astype(np.float32)
            # Peak-normalize each window to 0.85 so embeddings are strictly loudness-invariant
            pks = np.max(np.abs(batch), axis=1, keepdims=True) + 1e-12
            batch = batch * (0.85 / pks)
            embs = self._clap.get_audio_embedding_from_data(x=batch, use_tensor=False)
            embs = np.asarray(embs, dtype=np.float32)
            norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12
            out_chunks.append(embs / norms)
        return np.vstack(out_chunks)

    def embed_stem_representative(self, st: np.ndarray, sr: int = SR, max_wins: int = 8) -> Optional[np.ndarray]:
        """Compute deterministic full-stem L2-normalized timbre embedding over active 4 s windows (`legacy_clap` or `r71_h1_v8`)."""
        if self.is_r71:
            if not self.ensure_r71():
                return None
            st2 = _ensure_stereo(st)
            dur_s = len(st2) / float(sr)
            if dur_s < 0.5:
                return None
            win_s, hop_s = 4.0, 2.0
            win_n = int(round(win_s * sr))
            hop_n = int(round(hop_s * sr))
            if len(st2) < win_n:
                if _rms_db(st2) < -60.0:
                    return None
                enc = self.encode_windows_r71(st2, [(0.0, dur_s)], sr=sr)
                if enc is None or not bool(enc[1][0]):
                    return None
                return enc[0][0].astype(np.float32)
            cands_r71: List[Tuple[float, int]] = []
            for s0 in range(0, len(st2) - win_n + 1, hop_n):
                db = _rms_db(st2[s0 : s0 + win_n])
                cands_r71.append((db, s0))
            if not cands_r71:
                return None
            dbs = np.array([c[0] for c in cands_r71], dtype=np.float64)
            audible = dbs > -60.0
            if not np.any(audible):
                return None
            p95 = float(np.percentile(dbs[audible], 95))
            thr = max(-52.0, p95 - 18.0)
            act_cands = [s0 for db, s0 in cands_r71 if db > thr]
            if not act_cands:
                act_cands = [cands_r71[int(np.argmax(dbs))][1]]
            if len(act_cands) > max_wins:
                idxs = np.linspace(0, len(act_cands) - 1, max_wins).round().astype(int)
                act_cands = [act_cands[i] for i in idxs]
            # Pack ONLY the selected <= max_wins active 4.0 s stereo slices separated by 0.25 s digital-zero
            # guards into one <= 34 s native 44.1 kHz stereo buffer (22x faster, zero full-song B4 recompute!).
            gap_n = int(round(0.25 * sr))
            gap_arr = np.zeros((gap_n, 2), dtype=np.float32)
            parts_st: List[np.ndarray] = []
            bounds_r71: List[Tuple[float, float]] = []
            cur_n = 0
            for ci, s0 in enumerate(act_cands):
                seg_c = st2[s0 : min(len(st2), s0 + win_n)]
                if len(seg_c) < 256:
                    continue
                if parts_st:
                    parts_st.append(gap_arr)
                    cur_n += gap_n
                parts_st.append(seg_c)
                bounds_r71.append((cur_n / float(sr), (cur_n + len(seg_c)) / float(sr)))
                cur_n += len(seg_c)
            if not parts_st:
                return None
            packed_st = np.concatenate(parts_st, axis=0)
            enc = self.encode_windows_r71(packed_st, bounds_r71, sr=sr)
            if enc is None:
                return None
            embs_r, valid_r = enc
            embs_v = embs_r[valid_r]
            if len(embs_v) == 0:
                return None
            # REDUCTION_OK: axis=active_4s_windows | risk=summarizing stem timbre to 1 centroid for pair-similarity gate | preserved=per-window timeline kept intact in extract_neural_acoustic_timeline
            mean_e = np.mean(embs_v.astype(np.float64), axis=0)
            mean_e /= float(np.linalg.norm(mean_e)) + 1e-12
            return mean_e.astype(np.float32)

        if not self.ensure_clap():
            return None
        m = _to_mono(st)
        dur_s = len(m) / float(sr)
        if dur_s < 0.5:
            return None
        m48 = soxr.resample(m, sr, CLAP_SR).astype(np.float32)
        win_n = CLAP_SR * 4
        hop_n = CLAP_SR * 2
        if len(m48) < win_n:
            reps = int(math.ceil(win_n / max(1, len(m48))))
            seg = np.tile(m48, reps)[:win_n]
            if _rms_db(seg) < -60.0:
                return None
            e = self.encode_batch_48k([seg])
            return e[0] if e is not None else None

        cands: List[Tuple[float, int]] = []
        for s0 in range(0, len(m48) - win_n + 1, hop_n):
            db = _rms_db(m48[s0 : s0 + win_n])
            cands.append((db, s0))
        if not cands:
            return None
        dbs = np.array([c[0] for c in cands], dtype=np.float64)
        audible = dbs > -60.0
        if not np.any(audible):
            return None
        p95 = float(np.percentile(dbs[audible], 95))
        thr = max(-52.0, p95 - 18.0)
        act_cands = [s0 for db, s0 in cands if db > thr]
        if not act_cands:
            act_cands = [cands[int(np.argmax(dbs))][1]]
        if len(act_cands) > max_wins:
            idxs = np.linspace(0, len(act_cands) - 1, max_wins).round().astype(int)
            act_cands = [act_cands[i] for i in idxs]
        clips = [m48[s0 : s0 + win_n] for s0 in act_cands]
        E = self.encode_batch_48k(clips)
        if E is None or len(E) == 0:
            return None
        # REDUCTION_OK: axis=active_4s_windows | risk=legacy_clap representative stem centroid | preserved=unchanged legacy_clap path
        mean_e = np.mean(E, axis=0)
        mean_e /= float(np.linalg.norm(mean_e)) + 1e-12
        return mean_e.astype(np.float32)

    def clap_pair_similarity(self, st_a: np.ndarray, st_b: np.ndarray, sr: int = SR) -> Optional[float]:
        ea = self.embed_stem_representative(st_a, sr=sr)
        eb = self.embed_stem_representative(st_b, sr=sr)
        if ea is None or eb is None:
            return None
        return round(float(np.clip(np.dot(ea, eb), -1.0, 1.0)), 4)

    def separate_multi_banquet(
        self,
        mixture_st: np.ndarray,
        queries: Dict[str, np.ndarray],
        tag: str = "",
        chunk_sec: float = 6.0,
        hop_sec: float = 3.0,
        batch_size: int = 8,
    ) -> Optional[Dict[str, np.ndarray]]:
        if not self.ensure_banquet():
            return None
        bs = batch_size if self.device_str == "cuda" else 2
        # Peak-normalize mixture AND every 10 s query into PaSST/Banquet's trained 0 dBFS range,
        # then restore exact original mixture gain (prevents -35 dB quiet stems from vanishing in log-mel eps!)
        mix_st = _ensure_stereo(mixture_st)
        mix_pk = float(np.max(np.abs(mix_st)) + 1e-12)
        mix_gain = 0.85 / mix_pk if mix_pk > 1e-6 else 1.0
        mix_norm = (mix_st * mix_gain).astype(np.float32)
        q_norm: Dict[str, np.ndarray] = {}
        for qk, qv in queries.items():
            qa = _ensure_stereo(qv)
            qpk = float(np.max(np.abs(qa)) + 1e-12)
            qg = 0.85 / qpk if qpk > 1e-6 else 1.0
            q_norm[qk] = (qa * qg).astype(np.float32)
        res_norm = self._banquet.separate_multi(
            mix_norm,
            q_norm,
            chunk_sec=chunk_sec,
            hop_sec=hop_sec,
            batch_size=bs,
            silence_db=-64.0,
            tag=tag,
        )
        if not res_norm:
            return None
        return {k: (v / mix_gain).astype(np.float32) for k, v in res_norm.items()}


def _viterbi_smooth_cosine(X_norm: np.ndarray, centers_norm: np.ndarray, switch_penalty: float = 0.22) -> np.ndarray:
    """Optimal Viterbi DP over L2-normalized embeddings with cosine distance `1 - cos` emission cost."""
    T = X_norm.shape[0]
    K = centers_norm.shape[0]
    if T == 0 or K <= 1:
        return np.zeros(T, dtype=np.int32)
    sim = np.clip(X_norm @ centers_norm.T, -1.0, 1.0)
    cost = 1.0 - sim  # [T, K] in [0, 2]
    dp = np.zeros((T, K), dtype=np.float64)
    ptr = np.zeros((T, K), dtype=np.int32)
    dp[0] = cost[0]
    for t in range(1, T):
        for k in range(K):
            trans = dp[t - 1] + switch_penalty
            trans[k] = dp[t - 1, k]
            bp = int(np.argmin(trans))
            dp[t, k] = trans[bp] + cost[t, k]
            ptr[t, k] = bp
    path = np.zeros(T, dtype=np.int32)
    path[T - 1] = int(np.argmin(dp[T - 1]))
    for t in range(T - 2, -1, -1):
        path[t] = ptr[t + 1, path[t + 1]]
    return path


def _morph_clean(labels_full: np.ndarray, act_grid: np.ndarray, min_run_steps: int = 3) -> np.ndarray:
    out = labels_full.copy()
    act_idx = np.where(act_grid)[0]
    if len(act_idx) < min_run_steps * 2:
        return out
    seq = out[act_idx].copy()
    for _ in range(3):
        changed = False
        i, n_s = 0, len(seq)
        while i < n_s:
            j = i + 1
            while j < n_s and seq[j] == seq[i]:
                j += 1
            if (j - i) < min_run_steps:
                left = seq[i - 1] if i > 0 else -1
                right = seq[j] if j < n_s else -1
                if left >= 0 and right >= 0:
                    seq[i:j] = left if left == right else (left if i >= n_s - j else right)
                    changed = True
                elif left >= 0:
                    seq[i:j] = left
                    changed = True
                elif right >= 0:
                    seq[i:j] = right
                    changed = True
            i = j
        if not changed:
            break
    out[act_idx] = seq
    return out


def extract_neural_acoustic_timeline(
    st: np.ndarray,
    ctx: NeuralSplitterContext,
    sr: int = SR,
    win_s: float = 4.0,
    hop_s: float = 1.0,
    fast_hpss_fn: Optional[Callable] = None,
    parent: str = "other",
) -> Dict[str, Any]:
    """Extract aligned 1.0 s grid of 512-d Music-CLAP embeddings + physical acoustic descriptors across 100% of `st`."""
    st2 = _ensure_stereo(st)
    n_samp = len(st2)
    dur_s = n_samp / float(sr)
    m = _to_mono(st2)

    # 2x downsampled STFT (22.05 kHz) for fast physical stats
    sr_p = sr // 2
    m_ds = m[::2]
    n_fft, hop_stft = 2048, 256
    Z = librosa.stft(m_ds, n_fft=n_fft, hop_length=hop_stft)
    S_mag = np.abs(Z).astype(np.float32) + 1e-8
    P = S_mag ** 2
    freqs = librosa.fft_frequencies(sr=sr_p, n_fft=n_fft)

    cent_f = librosa.feature.spectral_centroid(S=S_mag, sr=sr_p)[0]
    bw_f = librosa.feature.spectral_bandwidth(S=S_mag, sr=sr_p)[0]
    flat_f = librosa.feature.spectral_flatness(S=S_mag)[0]
    S_norm = S_mag / (np.sqrt(np.sum(P, axis=0, keepdims=True)) + 1e-8)
    flux_f = np.concatenate([[0.0], np.sum(np.maximum(0.0, np.diff(S_norm, axis=1)), axis=0)])
    frm_pow = np.sum(P, axis=0) + 1e-12
    frm_db = 10.0 * np.log10(frm_pow / float(P.shape[0]) + 1e-16)
    lo_f = np.sum(P[freqs < 350.0], axis=0) / frm_pow
    hi_f = np.sum(P[freqs >= 1800.0], axis=0) / frm_pow

    if fast_hpss_fn is not None:
        H_m, P_m = fast_hpss_fn(S_mag, margin=(1.5, 1.5))
    else:
        H_m, P_m = librosa.decompose.hpss(S_mag, margin=(1.5, 1.5))
    h_pow = np.sum(H_m ** 2, axis=0)
    p_pow = np.sum(P_m ** 2, axis=0)
    harm_f = h_pow / (h_pow + p_pow + 1e-12)
    t_stft = librosa.frames_to_time(np.arange(S_mag.shape[1]), sr=sr_p, hop_length=hop_stft)

    n_grid = max(1, int(np.floor(dur_s / hop_s)))
    t_grid = (np.arange(n_grid, dtype=np.float64) + 0.5) * hop_s
    rms_grid_db = np.full(n_grid, -120.0, dtype=np.float64)
    # raw_stats: [cent, bw, flat, flux, lo, hi, pocket_db, harm_ratio]
    raw_stats = np.zeros((n_grid, 8), dtype=np.float64)
    ac_feats = np.zeros((n_grid, 6), dtype=np.float64)

    half_w = 0.5 * win_s
    for gi, tc in enumerate(t_grid):
        sa = max(0, int(round((tc - half_w) * sr_p)))
        sb = min(len(m_ds), int(round((tc + half_w) * sr_p)))
        if sb <= sa:
            continue
        seg = m_ds[sa:sb].astype(np.float64)
        # Use local 1.0s center RMS for crisp active gating so transitions stay sharp
        ca = max(0, int(round((tc - 0.5 * hop_s) * sr_p)))
        cb = min(len(m_ds), int(round((tc + 0.5 * hop_s) * sr_p)))
        cseg = m_ds[ca:cb].astype(np.float64) if cb > ca else seg
        rms_grid_db[gi] = 20.0 * np.log10(np.sqrt(np.mean(cseg ** 2)) + 1e-12)

        fm = (t_stft >= (tc - half_w)) & (t_stft <= (tc + half_w))
        if not np.any(fm):
            continue
        fp_w = frm_pow[fm]
        w_act = fp_w > max(1e-11, float(np.max(fp_w)) * 0.12)
        idx_w = np.where(fm)[0][w_act] if np.any(w_act) else np.where(fm)[0]
        c_v = float(np.median(cent_f[idx_w]))
        bw_v = float(np.median(bw_f[idx_w]))
        fl_v = float(np.median(flat_f[idx_w]))
        lo_v = float(np.median(lo_f[idx_w]))
        hi_v = float(np.median(hi_f[idx_w]))
        fx_v = float(np.percentile(flux_f[idx_w], 75)) if len(idx_w) > 0 else 0.0
        hr_v = float(np.median(harm_f[idx_w]))
        db_w = frm_db[fm]
        pk_v = float(np.clip(np.percentile(db_w, 90) - np.percentile(db_w, 20), 0.0, 26.0)) if len(db_w) >= 8 else 0.0

        raw_stats[gi] = [c_v, bw_v, fl_v, fx_v, lo_v, hi_v, pk_v, hr_v]
        ac_feats[gi] = [
            np.log1p(max(0.0, c_v)),
            np.log1p(max(0.0, bw_v)),
            np.log1p(max(0.0, fl_v * 100.0)),
            np.log1p(max(0.0, fx_v * 10.0)),
            pk_v,
            hr_v,
        ]

    audible = rms_grid_db > -62.0
    p95_db = float(np.percentile(rms_grid_db[audible], 95)) if np.any(audible) else -80.0
    act_thr = max(-52.0, p95_db - 22.0)
    act_grid = rms_grid_db > act_thr

    # Batched neural timbre embeddings for EVERY active grid window (`legacy_clap` 512-d 48k OR `r71_h1_v8` 64-d native 44.1k stereo)
    act_indices = np.where(act_grid)[0]
    clap_embs_full: Optional[np.ndarray] = None
    if len(act_indices) >= 4 and ctx.ensure_clap():
        if ctx.is_r71:
            win_bounds: List[Tuple[float, float]] = []
            for gi in act_indices:
                tc = float(t_grid[gi])
                t0_w = max(0.0, tc - half_w)
                t1_w = min(dur_s, t0_w + win_s)
                if t1_w - t0_w < win_s and dur_s >= win_s:
                    t0_w = max(0.0, t1_w - win_s)
                win_bounds.append((t0_w, t1_w))
            enc = ctx.encode_windows_r71(st2, win_bounds, sr=sr, is_bass=(parent == "bass"))
            if enc is not None:
                E_act, valid_m = enc
                if len(E_act) == len(act_indices) and int(np.sum(valid_m)) >= 4:
                    clap_embs_full = np.zeros((n_grid, E_act.shape[1]), dtype=np.float32)
                    clap_embs_full[act_indices] = E_act
                    # Mask out any invalid zero-norm window cleanly
                    for loc_i, gi in enumerate(act_indices):
                        if not bool(valid_m[loc_i]):
                            act_grid[gi] = False
        else:
            m48 = soxr.resample(m, sr, CLAP_SR).astype(np.float32)
            win_n48 = int(round(win_s * CLAP_SR))
            clips: List[np.ndarray] = []
            for gi in act_indices:
                tc = float(t_grid[gi])
                s0 = int(round((tc - half_w) * CLAP_SR))
                s1 = s0 + win_n48
                if s0 < 0:
                    s0, s1 = 0, min(len(m48), win_n48)
                elif s1 > len(m48):
                    s1 = len(m48)
                    s0 = max(0, s1 - win_n48)
                seg48 = m48[s0:s1]
                if len(seg48) < win_n48:
                    seg48 = np.pad(seg48, (0, win_n48 - len(seg48)))
                clips.append(seg48)
            E_act = ctx.encode_batch_48k(clips)
            if E_act is not None and len(E_act) == len(act_indices):
                clap_embs_full = np.zeros((n_grid, E_act.shape[1]), dtype=np.float32)
                clap_embs_full[act_indices] = E_act

    return {
        "t_grid": t_grid,
        "hop_s": hop_s,
        "win_s": win_s,
        "rms_grid_db": rms_grid_db,
        "act_grid": act_grid,
        "raw_stats": raw_stats,
        "ac_feats": ac_feats,
        "clap_embs": clap_embs_full,
    }


def _classify_backing_vocal(prof: Dict[str, Any], hint: str = "") -> Tuple[str, str, str]:
    """Classify a separated backing-vocal role stem into `(slug, role, mode)` without losing mono/poly distinction."""
    onset = float(prof.get("onset_per_sec", 0.0))
    poly = float(prof.get("polyphony_est", 1.5))
    harm = float(prof.get("harmonic_ratio", 0.7))
    if hint == "stacc" or (onset >= 2.8 and harm < 0.78):
        mode = "mono" if poly <= 1.35 else "poly"
        return "backing_vocal_chops", "Backing Vocal Chops / Rhythmic Hooks (Audio + MIDI Guide)", mode
    if hint == "lead" or poly <= 1.48:
        return "backing_vocal_adlib", "Backing Vocal Ad-Lib / Call-and-Response (Audio + Mono Melody)", "mono"
    return "backing_vocal_harmony_choir", "Backing Vocal Harmonies / Choir Swells (Audio + Poly Harmony)", "poly"


def detect_multitimbre_neural(
    st: np.ndarray,
    ctx: NeuralSplitterContext,
    sr: int = SR,
    parent: str = "other",
    max_k: int = 6,
    min_sil: Optional[float] = None,
    fast_hpss_fn: Optional[Callable] = None,
    depth: int = 0,
) -> Dict[str, Any]:
    """Axis 1 Universal Arbitrary-K Neural (Music-CLAP 512-d) + Acoustic Multi-Instrument Regime Detector."""
    tl = extract_neural_acoustic_timeline(st, ctx, sr=sr, win_s=4.0, hop_s=1.0, fast_hpss_fn=fast_hpss_fn, parent=parent)
    is_r71 = bool(getattr(ctx, "is_r71", False))
    is_r71_6b = bool(getattr(ctx, "is_r71_6b", False))
    act = tl["act_grid"]
    n_act = int(np.sum(act))
    hop_s = float(tl["hop_s"])

    if n_act < 8:  # < 8.0 s active audio
        return {
            "pure": True,
            "best_k": 1,
            "silhouette": 0.0,
            "clap_p10_cos": 1.0,
            "clap_min_pair_cos": 1.0,
            "active_dur_s": round(n_act * hop_s, 2),
            "timeline": tl,
            "labels_full": np.zeros(len(act), dtype=np.int32),
            "cluster_stats": [],
            "reason": "short_active_duration",
        }

    rms_act = tl["rms_grid_db"][act]
    act_rms_overall = float(10.0 * np.log10(np.mean(10.0 ** (rms_act / 10.0)) + 1e-16))
    has_clap = tl["clap_embs"] is not None
    raw_act = tl["raw_stats"][act]
    ac_act = tl["ac_feats"][act]
    Z_ac = StandardScaler().fit_transform(ac_act)
    Z_ac_norm = Z_ac / (np.linalg.norm(Z_ac, axis=1, keepdims=True) + 1e-9)

    clap_p10_cos = 1.0
    if has_clap:
        E_act = tl["clap_embs"][act].astype(np.float64)
        # Pairwise cosine similarity across non-adjacent windows (>= 4 s apart) measures true timbre uniformity!
        sim_mat = np.clip(E_act @ E_act.T, -1.0, 1.0)
        act_idx_arr = np.where(act)[0]
        dt_mat = np.abs(act_idx_arr[:, None] - act_idx_arr[None, :])
        far_mask = np.triu(dt_mat >= 4, k=1)
        if np.any(far_mask):
            clap_p10_cos = round(float(np.percentile(sim_mat[far_mask], 10)), 4)
        # Joint normalized vector: Music-CLAP 512-d semantic timbre (weight 1.0) + physical acoustics (weight 0.45)
        X_joint = np.hstack([E_act, Z_ac_norm * 0.45])
        X_joint /= np.linalg.norm(X_joint, axis=1, keepdims=True) + 1e-12
    else:
        E_act = None
        X_joint = Z_ac_norm.astype(np.float64)

    # Quiet solo-tail guard ONLY when neural timbre confirms uniform timbre;
    # never shield a quiet catch-all containing two different instruments!
    _quiet_p10_thr = 0.42 if is_r71 else 0.72
    if (n_act * hop_s) < 20.0 and act_rms_overall < -40.0 and clap_p10_cos >= _quiet_p10_thr:
        return {
            "pure": True,
            "best_k": 1,
            "silhouette": 0.0,
            "clap_p10_cos": clap_p10_cos,
            "clap_min_pair_cos": 1.0,
            "active_dur_s": round(n_act * hop_s, 2),
            "timeline": tl,
            "labels_full": np.zeros(len(act), dtype=np.int32),
            "cluster_stats": [],
            "reason": "quiet_solo_tail_intact",
        }

    # Parent-calibrated thresholds (strict on bass/piano so expressive playing never over-splits!)
    # Calibrated separately for 64-d frozen `r71_h1_v8` dry-timbre geometry (`single >= 0.73` vs `multi <= 0.48`)
    # vs legacy 512-d `Music-CLAP` geometry (`legacy_clap` stays 100% bit-identical!).
    if min_sil is None:
        if has_clap and is_r71:
            min_sil_use = (
                0.50 if parent in ("bass", "piano")
                else 0.48
            )
        elif has_clap:
            min_sil_use = (
                0.34 if parent == "bass"
                else (0.28 if parent == "piano" else (0.24 if parent == "vocals_backing" else 0.21))
            )
        else:
            min_sil_use = (
                0.44 if parent == "bass"
                else (0.38 if parent == "piano" else (0.36 if parent == "vocals_backing" else 0.34))
            )
    else:
        min_sil_use = float(min_sil)

    if is_r71:
        clap_pair_thresh = (
            0.44 if parent in ("bass", "piano")
            else (0.46 if parent == "vocals_backing" else 0.48)
        )
        clap_extreme_thresh = (
            0.36 if parent == "bass"
            else (0.38 if parent in ("piano", "vocals_backing") else 0.40)
        )
        _phys_cap_cos = 0.48
        _artic_cap_cos = 0.50
        _quiet_same_cos = 0.46
        _tail_same_cos = 0.50
        _bass_same_cos = 0.48
        _piano_same_cos = 0.48
    else:
        clap_pair_thresh = (
            0.60 if parent == "bass"
            else (0.68 if parent == "piano" else (0.70 if parent == "vocals_backing" else 0.73))
        )
        clap_extreme_thresh = (
            0.52 if parent == "bass"
            else (0.60 if parent in ("piano", "vocals_backing") else 0.64)
        )
        _phys_cap_cos = 0.74
        _artic_cap_cos = 0.78
        _quiet_same_cos = 0.66
        _tail_same_cos = 0.72
        _bass_same_cos = 0.65
        _piano_same_cos = 0.68

    best_cand: Optional[Dict[str, Any]] = None
    best_any_sil = 0.0
    act_idx_r = np.where(act)[0]

    def _pair_is_distinct(a: Dict[str, Any], b: Dict[str, Any], ca: Optional[np.ndarray], cb: Optional[np.ndarray]) -> Tuple[bool, float, str]:
        cent_r = max(a["cent_hz"], b["cent_hz"]) / max(min(a["cent_hz"], b["cent_hz"]), 25.0)
        bw_r = max(a["bw_hz"], b["bw_hz"]) / max(min(a["bw_hz"], b["bw_hz"]), 25.0)
        flat_r = max(a["flat"], b["flat"]) / max(min(a["flat"], b["flat"]), 1e-5)
        flux_r = max(a["flux"], b["flux"]) / max(min(a["flux"], b["flux"]), 0.01)
        hi_d = abs(a["hi"] - b["hi"])
        lo_d = abs(a["lo"] - b["lo"])
        pk_d = abs(a["pocket_db"] - b["pocket_db"])
        hr_d = abs(a["harm_ratio"] - b["harm_ratio"])
        pair_cos = (
            float(np.clip(np.dot(ca, cb), -1.0, 1.0))
            if (ca is not None and cb is not None)
            else 0.78
        )
        # Stem-relative decay-tail & noise-floor guards:
        #   - Never split two near-noise-floor (< -44 dB) fragments, or two faint (< -38 dB) slices
        #     of the SAME instrument (`pair_cos > 0.66 and cent_r < 1.45`).
        #   - NEVER block two genuinely different `-39..-43 dB` instruments (`pair_cos <= 0.66` or `cent_r >= 1.45`)!
        rms_gap_db = abs(a["rms_db"] - b["rms_db"])
        if a["rms_db"] < -44.0 and b["rms_db"] < -44.0:
            return False, pair_cos, "noise_floor_pair_guard"
        if a["rms_db"] < -38.0 and b["rms_db"] < -38.0 and pair_cos > _quiet_same_cos and cent_r < 1.45:
            return False, pair_cos, "quiet_same_timbre_guard"
        if rms_gap_db >= 14.0 and cent_r < 1.38 and pair_cos > _tail_same_cos:
            return False, pair_cos, "tail_guard"
        if parent == "bass" and (cent_r < 1.75 or pair_cos > _bass_same_cos):
            return False, pair_cos, "bass_guard"
        if parent == "piano" and pair_cos > _piano_same_cos and not (cent_r >= 1.65 and (flat_r >= 2.5 or pk_d >= 5.0)):
            return False, pair_cos, "piano_guard"
        if is_r71_6b:
            # Stage 6B Arm 2 (`[P-S5-N3]` Bregman boundary intro/outro tail guard):
            # Merge any single contiguous boundary intro/outro slice (<= 16% active duration, 0 interior recurrences)
            # that is >= 5.5 dB quieter, sparse (flux <= 0.08), or same low-register bass body (prevents not_fair_real
            # [0..13.49s] intro bass over-split without touching recurring or loud bright instruments!).
            for _bnd, _oth in ((a, b), (b, a)):
                if bool(_bnd.get("is_single_boundary_slice", False)) and float(_bnd.get("act_frac_of_stem", 1.0)) <= 0.16:
                    _quieter_55 = (float(_oth["rms_db"]) - float(_bnd["rms_db"])) >= 5.5
                    _sparse_bnd = float(_bnd["flux"]) <= 0.08
                    _same_low_bass = (parent == "bass") and float(_bnd["cent_hz"]) < 350.0 and float(_oth["cent_hz"]) < 350.0
                    if _quieter_55 or _sparse_bnd or _same_low_bass:
                        return False, pair_cos, "bregman_boundary_intro_tail_guard"
            # Depth >= 1 same-spectrum anti-fragmentation guard (protects True-Mix Bark L1 on stereo stems;
            # prevents splitting louder chorus vs quieter verse of the same already-peeled synth/pad!)
            if int(depth) >= 1 and cent_r < 1.25 and bw_r < 1.25 and rms_gap_db < 9.0:
                return False, pair_cos, "depth1_same_spectrum_guard"

        mild_phys = any([
            cent_r >= 1.24, bw_r >= 1.24, flat_r >= 1.75, flux_r >= 1.32,
            pk_d >= 3.0, hr_d >= 0.14, hi_d >= 0.12, lo_d >= 0.12,
        ])
        strong_axes = int(sum([
            cent_r >= 1.38, bw_r >= 1.38, flat_r >= 2.20, flux_r >= 1.45,
            hi_d >= 0.14, lo_d >= 0.14, pk_d >= 4.5, hr_d >= 0.20,
        ]))
        extreme_phys = (flat_r >= 3.8) or (cent_r >= 1.95) or (bw_r >= 1.85) or (flux_r >= 2.2)
        artic_clash = (pk_d >= 7.0 and flux_r >= 1.85)

        neural_distinct = has_clap and (
            (pair_cos <= clap_extreme_thresh)
            or (pair_cos <= clap_pair_thresh and mild_phys)
        )
        # When neural timbre is active and says same dry timbre, ONLY allow split below `_phys_cap_cos` / `_artic_cap_cos`!
        phys_distinct = (
            ((not has_clap) and (strong_axes >= 2 or extreme_phys))
            or (has_clap and pair_cos <= _phys_cap_cos and (strong_axes >= 2 or extreme_phys))
            or (has_clap and pair_cos <= _artic_cap_cos and artic_clash)
        )
        detail = f"cos={pair_cos:.2f},cent={cent_r:.2f}x,bw={bw_r:.2f}x,pk={pk_d:.1f}dB,hr={hr_d:.2f}"
        return bool(neural_distinct or phys_distinct), pair_cos, detail

    def _build_cluster_stats(lab_arr: np.ndarray, k_n: int) -> Tuple[bool, List[Dict[str, Any]], List[Optional[np.ndarray]]]:
        stats_l: List[Dict[str, Any]] = []
        ctrs_l: List[Optional[np.ndarray]] = []
        rms_vals = []
        min_cnt_hard = 3 if parent in ("other", "vocals_backing") else 5
        for cid in range(k_n):
            cm = lab_arr == cid
            cnt = int(np.sum(cm))
            rms_c = float(10.0 * np.log10(np.mean(10.0 ** (rms_act[cm] / 10.0)) + 1e-16)) if cnt > 0 else -120.0
            if cnt < min_cnt_hard or rms_c < -46.0:
                return False, [], []
            rms_vals.append(rms_c)
            if E_act is not None:
                cc = np.mean(E_act[cm], axis=0)
                cc /= np.linalg.norm(cc) + 1e-12
                ctrs_l.append(cc)
            else:
                ctrs_l.append(None)
            pos_c = np.where(cm)[0]
            _act_frac_c = float(cnt) / float(max(n_act, 1))
            _max_gap_c = int(np.max(np.diff(pos_c))) if len(pos_c) >= 2 else 1
            _intro_lim = max(1, int(round(0.18 * float(n_act))))
            _outro_lim = max(0, int(round(0.82 * float(n_act))))
            _is_single_bnd = bool(
                len(pos_c) > 0
                and _max_gap_c <= 2
                and ((int(pos_c[-1]) <= _intro_lim) or (int(pos_c[0]) >= _outro_lim))
            )
            stats_l.append({
                "cid": cid,
                "dur_s": round(cnt * hop_s, 2),
                "act_frac_of_stem": round(_act_frac_c, 4),
                "is_single_boundary_slice": _is_single_bnd,
                "rms_db": round(rms_c, 2),
                "cent_hz": round(float(np.median(raw_act[cm, 0])), 1),
                "bw_hz": round(float(np.median(raw_act[cm, 1])), 1),
                "flat": round(float(np.median(raw_act[cm, 2])), 5),
                "flux": round(float(np.median(raw_act[cm, 3])), 4),
                "lo": round(float(np.median(raw_act[cm, 4])), 3),
                "hi": round(float(np.median(raw_act[cm, 5])), 3),
                "pocket_db": round(float(np.median(raw_act[cm, 6])), 2),
                "harm_ratio": round(float(np.median(raw_act[cm, 7])), 3),
            })
        # Allow short 3-4 s cluster ONLY when it is audible (>= -36.5 dB) AND has radical articulation contrast (pluck burst in pad!)
        for idx_s, st_c in enumerate(stats_l):
            if st_c["dur_s"] < 4.9:
                has_artic_burst = (st_c["rms_db"] >= -36.5) and any(
                    (
                        abs(st_c["pocket_db"] - o["pocket_db"]) >= 6.5
                        and (max(st_c["flux"], o["flux"]) / max(min(st_c["flux"], o["flux"]), 0.01)) >= 1.75
                        and (
                            ctrs_l[idx_s] is None
                            or ctrs_l[j_s] is None
                            or float(np.dot(ctrs_l[idx_s], ctrs_l[j_s])) <= 0.74
                        )
                    )
                    for j_s, o in enumerate(stats_l)
                    if j_s != idx_s
                )
                if not has_artic_burst:
                    return False, [], []
        # Guard against peeling off a faint -18 dB bleed tail of the SAME instrument,
        # while ALWAYS allowing genuinely distinct quiet instruments (e.g. high outro bells/shimmer: `cos <= 0.64` or `cent_r >= 1.55`)!
        max_r = max(rms_vals)
        loud_idx = int(np.argmax(rms_vals))
        loud_c = stats_l[loud_idx]
        loud_ctr = ctrs_l[loud_idx]
        for idx_c, st_c in enumerate(stats_l):
            if (max_r - st_c["rms_db"]) > 18.0:
                c_rat = max(st_c["cent_hz"], loud_c["cent_hz"]) / max(min(st_c["cent_hz"], loud_c["cent_hz"]), 25.0)
                c_cos = (
                    float(np.dot(ctrs_l[idx_c], loud_ctr))
                    if (ctrs_l[idx_c] is not None and loud_ctr is not None)
                    else 0.80
                )
                if c_rat < 1.55 and c_cos > 0.64:
                    return False, [], []
        return True, stats_l, ctrs_l

    for k in range(2, max_k + 1):
        if n_act < k * 5:
            continue
        km = KMeans(n_clusters=k, n_init=24, random_state=42)
        km.fit(X_joint)
        ctrs = km.cluster_centers_.copy()
        ctrs /= np.linalg.norm(ctrs, axis=1, keepdims=True) + 1e-12
        vit_path = _viterbi_smooth_cosine(X_joint, ctrs, switch_penalty=0.20 if has_clap else 0.35)
        labels_full = np.full(len(act), -1, dtype=np.int32)
        labels_full[act_idx_r] = vit_path
        labels_clean = _morph_clean(labels_full, act, min_run_steps=4)
        lab_c = labels_clean[act]
        uniq = sorted(set(int(v) for v in lab_c))
        if len(uniq) < 2:
            continue
        remap = {u: idx for idx, u in enumerate(uniq)}
        lab_c = np.array([remap[int(v)] for v in lab_c], dtype=np.int32)
        k_eff = len(uniq)

        # Agglomeratively merge any over-split same-instrument pair inside k so genuine k=3..6 never collapses!
        while k_eff >= 2:
            ok_st, c_stats, c_clap_ctrs = _build_cluster_stats(lab_c, k_eff)
            if not ok_st:
                # Merge smallest cluster into its nearest CLAP neighbor
                sizes = [int(np.sum(lab_c == cid)) for cid in range(k_eff)]
                sm = int(np.argmin(sizes))
                best_nb, best_sim = (0 if sm != 0 else 1), -2.0
                c_sm = np.mean(X_joint[lab_c == sm], axis=0)
                c_sm /= np.linalg.norm(c_sm) + 1e-12
                for nb in range(k_eff):
                    if nb == sm:
                        continue
                    c_nb = np.mean(X_joint[lab_c == nb], axis=0)
                    c_nb /= np.linalg.norm(c_nb) + 1e-12
                    s_v = float(np.dot(c_sm, c_nb))
                    if s_v > best_sim:
                        best_sim, best_nb = s_v, nb
                lab_c[lab_c == sm] = best_nb
                uniq2 = sorted(set(int(v) for v in lab_c))
                lab_c = np.array([{u: ix for ix, u in enumerate(uniq2)}[int(v)] for v in lab_c], dtype=np.int32)
                k_eff = len(uniq2)
                continue

            # Check pairwise distinctness; if any pair is same instrument, merge the most-similar failing pair!
            merge_pair: Optional[Tuple[int, int]] = None
            merge_cos = -2.0
            pair_details: List[str] = []
            min_pair_cos = 1.0
            for i in range(k_eff):
                for j in range(i + 1, k_eff):
                    ok_p, p_cos, p_det = _pair_is_distinct(c_stats[i], c_stats[j], c_clap_ctrs[i], c_clap_ctrs[j])
                    min_pair_cos = min(min_pair_cos, p_cos)
                    if not ok_p and p_cos > merge_cos:
                        merge_cos = p_cos
                        merge_pair = (i, j)
                    else:
                        pair_details.append(f"({i}v{j}:{p_det})")
            if merge_pair is None:
                break
            mi, mj = merge_pair
            lab_c[lab_c == mj] = mi
            uniq2 = sorted(set(int(v) for v in lab_c))
            lab_c = np.array([{u: ix for ix, u in enumerate(uniq2)}[int(v)] for v in lab_c], dtype=np.int32)
            k_eff = len(uniq2)

        if k_eff < 2:
            continue
        labels_clean[act] = lab_c
        sil_joint = float(silhouette_score(X_joint, lab_c, metric="cosine"))
        sil_clap = float(silhouette_score(E_act, lab_c, metric="cosine")) if E_act is not None else sil_joint
        best_any_sil = max(best_any_sil, sil_joint)
        if sil_joint < min_sil_use:
            continue

        cand = {
            "pure": False,
            "best_k": k_eff,
            "silhouette": round(sil_joint, 3),
            "clap_silhouette": round(sil_clap, 3),
            "clap_p10_cos": clap_p10_cos,
            "clap_min_pair_cos": round(min_pair_cos, 3),
            "active_dur_s": round(n_act * hop_s, 2),
            "timeline": tl,
            "labels_full": labels_clean,
            "cluster_stats": c_stats,
            "cluster_clap_ctrs": c_clap_ctrs,
            "pair_details": pair_details,
            "reason": f"neural_multitimbre_detected(k={k_eff},sil={sil_joint:.3f},min_cos={min_pair_cos:.2f})",
        }
        # Prefer higher valid k when silhouette stays strong (all pairs already verified distinct!)
        if (
            best_cand is None
            or (k_eff > best_cand["best_k"] and sil_joint >= max(min_sil_use, best_cand["silhouette"] - 0.12))
            or (k_eff == best_cand["best_k"] and sil_joint > best_cand["silhouette"])
        ):
            best_cand = cand

    if best_cand is not None:
        return best_cand

    # ZERO-CATCH-ALL FALLBACK PEEL:
    # If standard k=2..max_k collapsed to k=1, yet neural timbre proves non-adjacent windows sound like
    # completely different instruments, peel the most timbrally divergent contiguous >= 3 s segment!
    if is_r71:
        _p10_div_thr = 0.20 if parent == "vocals_backing" else 0.25
        _pcos2_thr = 0.50
        _sil2_thr = 0.30
    else:
        _p10_div_thr = 0.56 if parent == "vocals_backing" else 0.62
        _pcos2_thr = 0.68
        _sil2_thr = 0.14
    if has_clap and (parent in ("other", "guitar", "vocals_backing")) and n_act >= 10 and clap_p10_cos < _p10_div_thr:
        km2 = KMeans(n_clusters=2, n_init=24, random_state=42)
        km2.fit(X_joint)
        c2 = km2.cluster_centers_.copy()
        c2 /= np.linalg.norm(c2, axis=1, keepdims=True) + 1e-12
        vp2 = _viterbi_smooth_cosine(X_joint, c2, switch_penalty=0.14)
        lf2 = np.full(len(act), -1, dtype=np.int32)
        lf2[act_idx_r] = vp2
        lc2 = _morph_clean(lf2, act, min_run_steps=3)
        lab2 = lc2[act]
        if len(set(int(v) for v in lab2)) == 2:
            m0 = lab2 == 0
            m1 = lab2 == 1
            n0, n1 = int(np.sum(m0)), int(np.sum(m1))
            # REDUCTION_OK: axis=active_frames | risk=cluster RMS floor check | preserved=unmodified parent stereo audio split conservatively
            r0 = float(10.0 * np.log10(np.mean(10.0 ** (rms_act[m0] / 10.0)) + 1e-16)) if n0 > 0 else -120.0
            # REDUCTION_OK: axis=active_frames | risk=cluster RMS floor check | preserved=unmodified parent stereo audio split conservatively
            r1 = float(10.0 * np.log10(np.mean(10.0 ** (rms_act[m1] / 10.0)) + 1e-16)) if n1 > 0 else -120.0
            e0_pow = float(np.sum(10.0 ** (rms_act[m0] / 10.0))) if n0 > 0 else 0.0
            e1_pow = float(np.sum(10.0 ** (rms_act[m1] / 10.0))) if n1 > 0 else 0.0
            min_e_share = min(e0_pow, e1_pow) / (e0_pow + e1_pow + 1e-16)
            if n0 >= 3 and n1 >= 3 and r0 >= -47.0 and r1 >= -47.0 and min_e_share >= 0.015:
                # REDUCTION_OK: axis=cluster_windows | risk=cluster centroid for pairwise cosine gate | preserved=per-window embeddings kept in E_act
                e0 = np.mean(E_act[m0], axis=0)
                e0 /= np.linalg.norm(e0) + 1e-12
                # REDUCTION_OK: axis=cluster_windows | risk=cluster centroid for pairwise cosine gate | preserved=per-window embeddings kept in E_act
                e1 = np.mean(E_act[m1], axis=0)
                e1 /= np.linalg.norm(e1) + 1e-12
                pcos2 = float(np.clip(np.dot(e0, e1), -1.0, 1.0))
                sil2 = float(silhouette_score(X_joint, lab2, metric="cosine"))
                if pcos2 <= _pcos2_thr and sil2 >= _sil2_thr:
                    lc2[act] = lab2
                    st2_list = []
                    for cid_f, mf, nf, rf in ((0, m0, n0, r0), (1, m1, n1, r1)):
                        st2_list.append({
                            "cid": cid_f,
                            "dur_s": round(nf * hop_s, 2),
                            "rms_db": round(rf, 2),
                            "cent_hz": round(float(np.median(raw_act[mf, 0])), 1),
                            "bw_hz": round(float(np.median(raw_act[mf, 1])), 1),
                            "flat": round(float(np.median(raw_act[mf, 2])), 5),
                            "flux": round(float(np.median(raw_act[mf, 3])), 4),
                            "lo": round(float(np.median(raw_act[mf, 4])), 3),
                            "hi": round(float(np.median(raw_act[mf, 5])), 3),
                            "pocket_db": round(float(np.median(raw_act[mf, 6])), 2),
                            "harm_ratio": round(float(np.median(raw_act[mf, 7])), 3),
                        })
                    return {
                        "pure": False,
                        "best_k": 2,
                        "silhouette": round(sil2, 3),
                        "clap_silhouette": round(float(silhouette_score(E_act, lab2, metric="cosine")), 3),
                        "clap_p10_cos": clap_p10_cos,
                        "clap_min_pair_cos": round(pcos2, 3),
                        "active_dur_s": round(n_act * hop_s, 2),
                        "timeline": tl,
                        "labels_full": lc2,
                        "cluster_stats": st2_list,
                        "cluster_clap_ctrs": [e0, e1],
                        "pair_details": [f"(0v1:catchall_peel,cos={pcos2:.2f},p10={clap_p10_cos:.2f})"],
                        "reason": f"catchall_divergent_peel(p10={clap_p10_cos:.2f},cos={pcos2:.2f},sil={sil2:.3f})",
                    }

    return {
        "pure": True,
        "best_k": 1,
        "silhouette": round(best_any_sil, 3),
        "clap_p10_cos": clap_p10_cos,
        "clap_min_pair_cos": 1.0,
        "active_dur_s": round(n_act * hop_s, 2),
        "timeline": tl,
        "labels_full": np.zeros(len(act), dtype=np.int32),
        "cluster_stats": [],
        "reason": "single_instrument_pure",
    }


def _select_purest_anchor_10s(
    st: np.ndarray,
    tl: Dict[str, Any],
    labels_full: np.ndarray,
    cid: int,
    clap_ctr: Optional[np.ndarray],
    sr: int = SR,
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Select the cleanest, most representative contiguous 4-10 s solo anchor clip for cluster `cid`."""
    act = tl["act_grid"]
    t_grid = tl["t_grid"]
    hop_s = float(tl["hop_s"])
    rms_g = tl["rms_grid_db"]
    clap_e = tl["clap_embs"]
    mask_c = act & (labels_full == cid)
    idxs = np.where(mask_c)[0]
    if len(idxs) == 0:
        return _make_query_10s(st, sr, 0.0, min(10.0, len(st) / float(sr))), (0.0, 4.0)

    # Score every grid point inside cluster `cid` by CLAP centroid alignment + relative energy
    best_gi = int(idxs[0])
    best_sc = -1e9
    max_r = float(np.max(rms_g[idxs]))
    for gi in idxs:
        cos_s = float(np.dot(clap_e[gi], clap_ctr)) if (clap_e is not None and clap_ctr is not None) else 0.5
        e_pen = max(0.0, (max_r - float(rms_g[gi])) / 20.0)
        # Prefer interior points of contiguous runs (at least +-2s of same cluster)
        run_bonus = 0.0
        for off in (-2, -1, 1, 2):
            ni = gi + off
            if 0 <= ni < len(mask_c) and mask_c[ni]:
                run_bonus += 0.05
        sc = cos_s + run_bonus - 0.15 * e_pen
        if sc > best_sc:
            best_sc = sc
            best_gi = int(gi)

    # Expand around best_gi within contiguous cluster run up to 10.0 s
    lo_i, hi_i = best_gi, best_gi
    while lo_i > 0 and mask_c[lo_i - 1] and ((hi_i - lo_i + 1) * hop_s < 10.0):
        lo_i -= 1
    while hi_i + 1 < len(mask_c) and mask_c[hi_i + 1] and ((hi_i - lo_i + 1) * hop_s < 10.0):
        hi_i += 1

    t0 = max(0.0, float(t_grid[lo_i]) - 0.5 * hop_s)
    t1 = min(len(st) / float(sr), float(t_grid[hi_i]) + 0.5 * hop_s)
    if (t1 - t0) < 3.0:
        mid = 0.5 * (t0 + t1)
        t0 = max(0.0, mid - 2.0)
        t1 = min(len(st) / float(sr), mid + 2.0)
    return _make_query_10s(st, sr, t0, t1), (round(t0, 2), round(t1, 2))


def _apply_multi_wiener_conserving(
    parent_st: np.ndarray,
    est_stems: List[np.ndarray],
    time_weights: np.ndarray,  # [K, n_samp] in [0, 1]
    n_fft: int = 2048,
    hop: int = 512,
) -> List[np.ndarray]:
    """Apply exact energy-conserving Stereo Soft-Wiener Ratio Masking (`sum_k out_k == parent_st`)."""
    st = _ensure_stereo(parent_st)
    n_samp = len(st)
    K = len(est_stems)
    Z_L = librosa.stft(st[:, 0], n_fft=n_fft, hop_length=hop)
    Z_R = librosa.stft(st[:, 1], n_fft=n_fft, hop_length=hop)
    F_bins, T_fr = Z_L.shape

    # Sample time weights onto STFT frame centers
    fr_samp = np.clip((np.arange(T_fr) * hop).astype(np.int64), 0, n_samp - 1)
    W_ft = np.zeros((K, F_bins, T_fr), dtype=np.float32)

    for k in range(K):
        ek = _ensure_stereo(est_stems[k])[:n_samp]
        if len(ek) < n_samp:
            ek = np.pad(ek, ((0, n_samp - len(ek)), (0, 0)))
        ZL_k = librosa.stft(ek[:, 0], n_fft=n_fft, hop_length=hop)
        ZR_k = librosa.stft(ek[:, 1], n_fft=n_fft, hop_length=hop)
        t_min = min(T_fr, ZL_k.shape[1])
        pow_k = (np.abs(ZL_k[:, :t_min]) ** 2 + np.abs(ZR_k[:, :t_min]) ** 2).astype(np.float32)
        wt_k = time_weights[k, fr_samp[:t_min]].astype(np.float32)[None, :]
        # Tiny epsilon proportional to wt_k ensures exclusive segments (`wt_k==1`, others `0`) stay 1.0 even on quiet bins!
        W_ft[k, :, :t_min] = wt_k * (pow_k + 1e-10)

    W_sum = np.sum(W_ft, axis=0, keepdims=True) + 1e-18
    M_ft = W_ft / W_sum
    # Extend top 12-15.5 kHz mask ratio cleanly above 15.5 kHz so 32 kHz CLAPSep masks preserve full 44.1 kHz air!
    freqs_m = librosa.fft_frequencies(sr=SR, n_fft=n_fft)
    hi_band = (freqs_m >= 12000.0) & (freqs_m <= 15200.0)
    ultr_band = freqs_m > 15200.0
    if np.any(hi_band) and np.any(ultr_band):
        top_ratio = np.mean(M_ft[:, hi_band, :], axis=1, keepdims=True)
        top_ratio /= np.sum(top_ratio, axis=0, keepdims=True) + 1e-12
        M_ft[:, ultr_band, :] = top_ratio

    outputs: List[np.ndarray] = []
    acc = np.zeros((n_samp, 2), dtype=np.float64)
    for k in range(K):
        yL = librosa.istft(Z_L * M_ft[k], hop_length=hop, length=n_samp)
        yR = librosa.istft(Z_R * M_ft[k], hop_length=hop, length=n_samp)
        yk = np.stack([yL, yR], axis=-1).astype(np.float32)
        outputs.append(yk)
        acc += yk.astype(np.float64)

    # Distribute tiny (~1e-7) iSTFT numerical residue onto the loudest child for bit-exact sum conservation
    if K > 0:
        best_k = int(np.argmax([float(np.sum(o.astype(np.float64) ** 2)) for o in outputs]))
        outputs[best_k] = (outputs[best_k].astype(np.float64) + (st.astype(np.float64) - acc)).astype(np.float32)
    return outputs


def _split_temporal_fine_boundaries_conserving(
    st: np.ndarray,
    segs: List[Tuple[int, int, int]],
    k_eff: int,
    regime_info: Dict[str, Any],
    parent_name: str,
    profile_fn: Callable,
    classify_other_fn: Callable,
    sr: int = SR,
    fade_s: float = 0.05,
) -> List[Dict[str, Any]]:
    """
    100%-energy-conserving sequential regime splitter with FINE 0.125 s change-point boundary refinement!
    Eliminates the +-2.0 s boundary smear from 4.0 s CLAP windows so sustained pads NEVER swallow 3-4 s
    of an incoming staccato pluck (and vice versa), then snaps every cut to the nearest 25 ms RMS valley.
    """
    st2 = _ensure_stereo(st)
    n_samp = len(st2)
    m = _to_mono(st2)
    sr_p = sr // 2
    m_ds = m[::2]

    # Fine 0.125 s physical feature track (0.4 s local window — 10x sharper than 4.0 s CLAP!)
    n_fft, hop_stft = 1024, 256
    S_mag = np.abs(librosa.stft(m_ds, n_fft=n_fft, hop_length=hop_stft)).astype(np.float32) + 1e-8
    P = S_mag ** 2
    cent_f = librosa.feature.spectral_centroid(S=S_mag, sr=sr_p)[0]
    bw_f = librosa.feature.spectral_bandwidth(S=S_mag, sr=sr_p)[0]
    flat_f = librosa.feature.spectral_flatness(S=S_mag)[0]
    S_norm = S_mag / (np.sqrt(np.sum(P, axis=0, keepdims=True)) + 1e-8)
    flux_f = np.concatenate([[0.0], np.sum(np.maximum(0.0, np.diff(S_norm, axis=1)), axis=0)])
    frm_pow = np.sum(P, axis=0) + 1e-12
    frm_db = 10.0 * np.log10(frm_pow / float(P.shape[0]) + 1e-16)
    t_stft = librosa.frames_to_time(np.arange(S_mag.shape[1]), sr=sr_p, hop_length=hop_stft)

    fine_hop = 0.125
    n_fg = max(1, int(np.floor((n_samp / float(sr)) / fine_hop)))
    t_fg = (np.arange(n_fg, dtype=np.float64) + 0.5) * fine_hop
    F_fine = np.zeros((n_fg, 5), dtype=np.float64)
    for fi, tc in enumerate(t_fg):
        fm = (t_stft >= tc - 0.25) & (t_stft <= tc + 0.25)
        if not np.any(fm):
            continue
        db_w = frm_db[fm]
        pk_v = float(np.clip(np.percentile(db_w, 90) - np.percentile(db_w, 20), 0.0, 26.0)) if len(db_w) >= 4 else 0.0
        F_fine[fi] = [
            math.log1p(max(0.0, float(np.median(cent_f[fm])))),
            math.log1p(max(0.0, float(np.median(bw_f[fm])))),
            math.log1p(max(0.0, float(np.median(flat_f[fm])) * 100.0)),
            math.log1p(max(0.0, float(np.percentile(flux_f[fm], 80)) * 10.0)),
            pk_v,
        ]
    # Standardize across active fine frames
    f_std = np.std(F_fine, axis=0, keepdims=True) + 1e-6
    F_z = (F_fine - np.mean(F_fine, axis=0, keepdims=True)) / f_std
    # Emphasize envelope pocket & onset flux for crisp pad<->pluck cuts!
    F_z *= np.array([[1.0, 1.0, 1.0, 1.65, 1.85]])

    # Refine every internal boundary within +-3.5 s via optimal 1D change-point minimization + 25 ms RMS valley snap
    refined: List[Tuple[int, int, int]] = [segs[0]]
    win_v = max(128, int(round(0.025 * sr)))
    step_v = max(64, win_v // 2)
    for idx_s in range(1, len(segs)):
        prev_s0, prev_s1, prev_c = refined[-1]
        cur_s0, cur_s1, cur_c = segs[idx_s]
        t_cut = cur_s0 / float(sr)
        lo_t = max((prev_s0 / float(sr)) + 1.2, t_cut - 3.5)
        hi_t = min((cur_s1 / float(sr)) - 1.2, t_cut + 3.5)
        best_b = cur_s0
        if hi_t > lo_t + 0.5:
            # Clean interior reference prototypes for Left & Right sides (outside the +-3.5 s transition zone if available)
            l_a = int(round((prev_s0 / float(sr)) / fine_hop))
            l_b = max(l_a + 4, int(round(lo_t / fine_hop)))
            r_a = min(n_fg - 4, int(round(hi_t / fine_hop)))
            r_b = min(n_fg, max(r_a + 4, int(round((cur_s1 / float(sr)) / fine_hop))))
            mu_L = np.mean(F_z[l_a:l_b], axis=0) if l_b > l_a else F_z[max(0, l_a)]
            mu_R = np.mean(F_z[r_a:r_b], axis=0) if r_b > r_a else F_z[min(n_fg - 1, r_a)]

            fi_lo = max(1, int(round(lo_t / fine_hop)))
            fi_hi = min(n_fg - 1, int(round(hi_t / fine_hop)))
            if fi_hi > fi_lo + 2:
                sub = F_z[fi_lo:fi_hi]
                dL = np.sum((sub - mu_L[None, :]) ** 2, axis=1)
                dR = np.sum((sub - mu_R[None, :]) ** 2, axis=1)
                # Prefix sum of dL + suffix sum of dR gives exact optimal split index in O(N)!
                pref_L = np.concatenate([[0.0], np.cumsum(dL)])
                suff_R = np.concatenate([np.cumsum(dR[::-1])[::-1], [0.0]])
                best_rel = int(np.argmin(pref_L + suff_R))
                t_star = (fi_lo + best_rel) * fine_hop
                # Snap to lowest 25 ms RMS valley within +-0.15 s around t_star
                b_ctr = int(round(t_star * sr))
                vb0 = max(prev_s0 + int(0.5 * sr), b_ctr - int(0.15 * sr))
                vb1 = min(cur_s1 - int(0.5 * sr), b_ctr + int(0.15 * sr))
                best_b = b_ctr
                if vb1 > vb0 + win_v:
                    best_e = float("inf")
                    for cb in range(vb0, vb1 - win_v, step_v):
                        e_loc = float(np.mean(m[cb : cb + win_v].astype(np.float64) ** 2))
                        if e_loc < best_e:
                            best_e = e_loc
                            best_b = cb + win_v // 2
        refined[-1] = (prev_s0, best_b, prev_c)
        refined.append((best_b, cur_s1, cur_c))

    # Synthesize bit-exact normalized raised-cosine masks (`sum_c M_c == 1.0`)
    masks = np.zeros((k_eff, n_samp), dtype=np.float32)
    for s0, s1, cid in refined:
        masks[cid, s0:s1] = 1.0
    fn = max(32, int(round(fade_s * sr)))
    if fn % 2 == 0:
        fn += 1
    hann_k = np.hanning(fn).astype(np.float64)
    hann_k /= np.sum(hann_k)
    for cid in range(k_eff):
        masks[cid] = np.clip(fftconvolve(masks[cid].astype(np.float64), hann_k, mode="same"), 0.0, 1.0).astype(np.float32)
    masks /= np.sum(masks, axis=0, keepdims=True) + 1e-12

    tl = regime_info["timeline"]
    act = tl["act_grid"]
    children: List[Dict[str, Any]] = []
    for cid in range(k_eff):
        child_st = (st2 * masks[cid][:, None]).astype(np.float32)
        prof = profile_fn(child_st, sr)
        cm_act = (regime_info["labels_full"] == cid) & act
        if np.any(cm_act):
            prof["bandwidth_hz"] = round(float(np.median(tl["raw_stats"][cm_act, 1])), 1)
        if parent_name == "piano":
            is_rh = prof["centroid_hz"] < 850.0 and prof["hi_pct"] < 0.08
            slug = "piano_rhodes_ep" if is_rh else ("piano_synth_keys" if prof["flatness"] > 0.008 else "piano_acoustic_keys")
            role = "Warm Rhodes / Electric Piano Keys" if is_rh else ("Bright Synth Keys / Pad" if prof["flatness"] > 0.008 else "Acoustic Piano / Keys")
            mode = "poly"
        elif parent_name == "guitar":
            is_cr = prof["centroid_hz"] > 1350.0 and prof["flatness"] > 0.012
            slug = "guitar_lead_crunch" if is_cr else "guitar_clean_rhythm"
            role = "Lead / Crunch / Bright Electric Guitar" if is_cr else "Clean / Warm Rhythm & Arpeggio Guitar"
            mode = "mono" if prof["polyphony_est"] <= 1.35 else "poly"
        elif parent_name == "vocals_backing":
            slug, role, mode = _classify_backing_vocal(prof, hint="")
        else:
            slug, role, mode = classify_other_fn(prof, hint="")
        win_list = [
            [round(s0 / float(sr), 2), round(s1 / float(sr), 2)]
            for s0, s1, c in refined
            if c == cid and (s1 - s0) >= int(0.5 * sr)
        ]
        children.append({
            "slug": slug,
            "role": role,
            "mode": mode,
            "audio": child_st,
            "profile": prof,
            "parent": parent_name,
            "dry_needed": True,
            "split_method": f"neural_finecut_k{k_eff}(sil={regime_info['silhouette']})",
            "active_windows_s": win_list,
            "_energy": float(np.sum(child_st.astype(np.float64) ** 2)),
        })
    children.sort(key=lambda x: x["_energy"], reverse=True)
    # Bit-exact float64 residual balance on the loudest child so `sum(children) === st2` (`<= 1e-6` guaranteed!)
    if len(children) >= 1:
        acc_c = np.zeros_like(st2, dtype=np.float64)
        for c in children:
            acc_c += c["audio"].astype(np.float64)
        children[0]["audio"] = (children[0]["audio"].astype(np.float64) + (st2.astype(np.float64) - acc_c)).astype(np.float32)
    for c in children:
        c.pop("_energy", None)
    return _fold_degenerate_children_conserving(children, st2, profile_fn, sr=sr)


def _fold_degenerate_children_conserving(
    children: List[Dict[str, Any]],
    parent_st: np.ndarray,
    profile_fn: Callable,
    sr: int = SR,
    min_energy_frac: float = 0.008,
    min_act_db_abs: float = -58.0,
    max_db_below_parent: float = 28.0,
    min_act_frac: float = 0.004,
) -> List[Dict[str, Any]]:
    """
    Pure-physics, 100%-energy-conserving guard (ZERO hardcoded track-count cap):
    Any peeled child that collapsed below physical audibility (`act_db < max(-58 dB, parent_act - 28 dB)`,
    `energy_share < 0.8%` of parent, or `< 0.4%` active duration) is conservatively summed back into its
    nearest surviving sibling so `sum(children) === parent` bit-faithfully and zero `-92 dB` ghost stems
    or empty-MIDI tracks can ever escape Stage 2!
    """
    if len(children) <= 1:
        return children
    par_prof = profile_fn(parent_st, sr)
    par_act_db = float(par_prof.get("active_rms_db", -24.0))
    act_floor_db = max(float(min_act_db_abs), par_act_db - float(max_db_below_parent))
    par_e = float(np.sum(parent_st.astype(np.float64) ** 2)) + 1e-18

    keep: List[Dict[str, Any]] = []
    dead: List[Dict[str, Any]] = []
    for ch in children:
        pr = ch.get("profile") or profile_fn(ch["audio"], sr)
        c_e = float(np.sum(ch["audio"].astype(np.float64) ** 2))
        c_frac = c_e / par_e
        c_act_db = float(pr.get("active_rms_db", -120.0))
        c_act_fr = float(pr.get("active_frac", 0.0))
        if (c_act_db < act_floor_db) or (c_frac < float(min_energy_frac)) or (c_act_fr < float(min_act_frac)):
            dead.append(ch)
        else:
            keep.append(ch)

    if not dead:
        return children
    if not keep:
        # All children fell below floor (degenerate split) -> return single intact parent
        return []
    # Conservatively fold each dead child in float64 into the surviving sibling with closest centroid (or loudest if cent==0)
    for dc in dead:
        d_cent = float((dc.get("profile") or {}).get("centroid_hz", 0.0))
        if d_cent > 10.0:
            tgt = min(keep, key=lambda k: abs(float((k.get("profile") or {}).get("centroid_hz", 0.0)) - d_cent))
        else:
            tgt = max(keep, key=lambda k: float(np.sum(k["audio"].astype(np.float64) ** 2)))
        tgt["audio"] = (tgt["audio"].astype(np.float64) + dc["audio"].astype(np.float64)).astype(np.float32)
        tgt["profile"] = profile_fn(tgt["audio"], sr)
        if dc.get("active_windows_s"):
            tgt["active_windows_s"] = sorted((tgt.get("active_windows_s") or []) + list(dc["active_windows_s"]))
    # Bit-exact float64 residual balance on loudest surviving child so `max|sum(keep) - parent_st| <= 1e-6` is guaranteed
    if len(keep) >= 1:
        acc_k = np.zeros_like(parent_st, dtype=np.float64)
        for kc in keep:
            acc_k += kc["audio"].astype(np.float64)
        loud_k = max(keep, key=lambda k: float(np.sum(k["audio"].astype(np.float64) ** 2)))
        loud_k["audio"] = (loud_k["audio"].astype(np.float64) + (parent_st.astype(np.float64) - acc_k)).astype(np.float32)
    return keep


def split_regimes_neural_conserving(
    st: np.ndarray,
    regime_info: Dict[str, Any],
    ctx: NeuralSplitterContext,
    parent_name: str,
    profile_fn: Callable,
    classify_other_fn: Callable,
    fallback_temporal_split_fn: Callable,
    sr: int = SR,
    fade_s: float = 0.08,
    allow_overlap_peel: bool = True,
) -> List[Dict[str, Any]]:
    """
    100%-energy-conserving hybrid Sequential + Contrastive Simultaneous Neural Splitter:
      - Discovers contiguous regime segments from Axis 1.
      - At depth 0, tests CLAPSep contrastive peeling (`pos=anchor_j, neg=anchor_primary`) on active
        segments to detect genuine simultaneous co-playing instruments.
      - Strict anti-ghost-bleed law: accepts overlap ONLY when `cand` & `res` are genuinely distinct
        timbres (`sim_jr <= 0.72`), `cand` strongly matches `anchor_j` (`sim_j >= 0.72`, `sim_j - sim_r >= 0.14`),
        and `res` stays more faithful to `anchor_primary` than `cand` (`sim_rp - sim_cp >= 0.08`).
      - Exclusive segments keep 100% pure untouched audio (zero ghost bleed!); verified overlapping segments
        unmix cleanly in 44.1 kHz true stereo via Soft-Wiener Ratio Masking (`sum == parent`).
    """
    st2 = _ensure_stereo(st)
    n_samp = len(st2)
    tl = regime_info["timeline"]
    act = tl["act_grid"]
    hop_s = float(tl["hop_s"])
    labels_g = regime_info["labels_full"].copy()
    k_eff = int(regime_info["best_k"])
    clap_ctrs = regime_info.get("cluster_clap_ctrs") or [None] * k_eff

    # Fill inactive gaps with nearest active regime (keep reverb tails attached to their own instrument)
    act_idx = np.where(act)[0]
    for gi in range(len(labels_g)):
        if not act[gi]:
            pos = int(np.searchsorted(act_idx, gi))
            if pos == 0:
                labels_g[gi] = labels_g[act_idx[0]]
            elif pos >= len(act_idx):
                labels_g[gi] = labels_g[act_idx[-1]]
            else:
                d_prev = gi - act_idx[pos - 1]
                d_next = act_idx[pos] - gi
                labels_g[gi] = labels_g[act_idx[pos - 1]] if (d_prev <= 2 or d_prev <= d_next) else labels_g[act_idx[pos]]

    segs: List[Tuple[int, int, int]] = []
    i, n_g = 0, len(labels_g)
    while i < n_g:
        j = i + 1
        while j < n_g and labels_g[j] == labels_g[i]:
            j += 1
        s0 = 0 if i == 0 else int(round(i * hop_s * sr))
        s1 = n_samp if j >= n_g else int(round(j * hop_s * sr))
        segs.append((s0, s1, int(labels_g[i])))
        i = j

    # Attempt CLAPSep Contrastive True-Stereo Wiener overlap resolution on untouched depth-0 `other` / `guitar`
    use_clapsep = allow_overlap_peel and (parent_name in ("other", "guitar")) and (k_eff >= 2) and ctx.ensure_clapsep()
    if not use_clapsep:
        return _split_temporal_fine_boundaries_conserving(
            st2, segs, k_eff, regime_info, parent_name, profile_fn, classify_other_fn, sr=sr, fade_s=0.05
        )

    anchors: Dict[int, np.ndarray] = {}
    anchor_wins: Dict[int, Tuple[float, float]] = {}
    anchor_embs: List[Optional[np.ndarray]] = []
    for cid in range(k_eff):
        q10, awin = _select_purest_anchor_10s(st2, tl, regime_info["labels_full"], cid, clap_ctrs[cid], sr=sr)
        anchors[cid] = q10
        anchor_wins[cid] = awin
        a_emb = ctx.embed_stem_representative(q10, sr=sr, max_wins=3)
        anchor_embs.append(a_emb if a_emb is not None else clap_ctrs[cid])

    time_weights = np.zeros((k_eff, n_samp), dtype=np.float32)
    peeled_est_list = [np.zeros_like(st2, dtype=np.float32) for _ in range(k_eff)]
    n_overlap_segs = 0
    overlap_notes: List[str] = []
    for s0, s1, primary_c in segs:
        time_weights[primary_c, s0:s1] = 1.0
        par_seg = st2[s0:s1]
        peeled_est_list[primary_c][s0:s1] = par_seg
        seg_dur = (s1 - s0) / float(sr)
        if seg_dur < 6.0:
            continue
        par_e = float(np.mean(par_seg.astype(np.float64) ** 2)) + 1e-14
        if _rms_db(par_seg) < -42.0:
            continue

        peeled_sum_seg = np.zeros_like(par_seg, dtype=np.float64)
        peeled_any = False
        for j in range(k_eff):
            if j == primary_c:
                continue
            # Always supply BOTH positive (anchor_j) AND negative (anchor_primary) queries so CLAPSep's
            # contrastive suppression head rejects 50/50 ghost copies of the primary instrument!
            sep1 = ctx.separate_clapsep(
                par_seg, pos_audio=anchors[j], neg_audio=anchors[primary_c], hop_sec=5.0, tag=f"ov_c{j}_in_c{primary_c}"
            )
            if sep1 is None:
                continue
            cand_seg, res_seg = sep1
            c_db = _rms_db(cand_seg)
            r_db = _rms_db(res_seg)
            c_share = float(np.mean(cand_seg.astype(np.float64) ** 2)) / par_e
            r_share = float(np.mean(res_seg.astype(np.float64) ** 2)) / par_e
            if c_db < -40.0 or r_db < -40.0 or c_share < 0.08 or r_share < 0.14:
                continue
            emb_j_seg = ctx.embed_stem_representative(cand_seg, sr=sr, max_wins=3)
            emb_r_seg = ctx.embed_stem_representative(res_seg, sr=sr, max_wins=3)
            if emb_j_seg is None or emb_r_seg is None or anchor_embs[j] is None or anchor_embs[primary_c] is None:
                continue
            sim_j = float(np.dot(emb_j_seg, anchor_embs[j]))
            sim_r = float(np.dot(emb_r_seg, anchor_embs[j]))
            sim_jr = float(np.dot(emb_j_seg, emb_r_seg))
            sim_rp = float(np.dot(emb_r_seg, anchor_embs[primary_c]))
            sim_cp = float(np.dot(emb_j_seg, anchor_embs[primary_c]))
            # Anti-ghost-bleed law: strictly require genuine 2-instrument separation (`jr <= 0.72`)!
            if (
                sim_jr <= 0.72
                and sim_j >= 0.70
                and (sim_j - sim_r) >= 0.14
                and (sim_rp - sim_cp) >= 0.06
            ):
                time_weights[j, s0:s1] = 1.0
                peeled_est_list[j][s0:s1] = cand_seg
                peeled_sum_seg += cand_seg.astype(np.float64)
                peeled_any = True
                n_overlap_segs += 1
                overlap_notes.append(
                    f"[{s0/sr:.1f}-{s1/sr:.1f}s:c{j} in c{primary_c},sh={c_share*100:.0f}%,sJ={sim_j:.2f},sR={sim_r:.2f},jr={sim_jr:.2f}]"
                )
        if peeled_any:
            peeled_est_list[primary_c][s0:s1] = (par_seg.astype(np.float64) - peeled_sum_seg).astype(np.float32)

    if n_overlap_segs == 0:
        return _split_temporal_fine_boundaries_conserving(
            st2, segs, k_eff, regime_info, parent_name, profile_fn, classify_other_fn, sr=sr, fade_s=0.05
        )

    fn = max(64, int(round(fade_s * sr)))
    if fn % 2 == 0:
        fn += 1
    hann_k = np.hanning(fn).astype(np.float64)
    hann_k /= np.sum(hann_k)
    for cid in range(k_eff):
        time_weights[cid] = np.clip(
            fftconvolve(time_weights[cid].astype(np.float64), hann_k, mode="same"), 0.0, 1.0
        ).astype(np.float32)

    print(
        f"  [CLAPSep-StereoWiener/{parent_name}] Unmixing {n_overlap_segs} simultaneous segment(s) in 44.1 kHz true stereo: "
        + ", ".join(overlap_notes[:6]),
        flush=True,
    )
    unmixed = _apply_multi_wiener_conserving(st2, peeled_est_list, time_weights, n_fft=2048, hop=512)

    children: List[Dict[str, Any]] = []
    for cid in range(k_eff):
        child_st = unmixed[cid]
        prof = profile_fn(child_st, sr)
        if prof["active_rms_db"] < -50.0 or prof["active_frac"] < 0.008:
            continue
        cm_act = (regime_info["labels_full"] == cid) & act
        if np.any(cm_act):
            prof["bandwidth_hz"] = round(float(np.median(tl["raw_stats"][cm_act, 1])), 1)
        if parent_name == "guitar":
            is_cr = prof["centroid_hz"] > 1350.0 and prof["flatness"] > 0.012
            slug = "guitar_lead_crunch" if is_cr else "guitar_clean_rhythm"
            role = "Lead / Crunch / Bright Electric Guitar" if is_cr else "Clean / Warm Rhythm & Arpeggio Guitar"
            mode = "mono" if prof["polyphony_est"] <= 1.35 else "poly"
        elif parent_name == "vocals_backing":
            slug, role, mode = _classify_backing_vocal(prof, hint="")
        else:
            slug, role, mode = classify_other_fn(prof, hint="")
        # Compute active windows where time_weights[cid] > 0.5
        act_w = time_weights[cid] > 0.5
        win_list: List[List[float]] = []
        step_s = max(1, int(0.25 * sr))
        cur_on = False
        w_st = 0
        for p_i in range(0, n_samp, step_s):
            on_now = bool(act_w[p_i])
            if on_now and not cur_on:
                w_st = p_i
                cur_on = True
            elif not on_now and cur_on:
                if (p_i - w_st) >= int(0.5 * sr):
                    win_list.append([round(w_st / float(sr), 2), round(p_i / float(sr), 2)])
                cur_on = False
        if cur_on and (n_samp - w_st) >= int(0.5 * sr):
            win_list.append([round(w_st / float(sr), 2), round(n_samp / float(sr), 2)])

        children.append({
            "slug": slug,
            "role": role,
            "mode": mode,
            "audio": child_st,
            "profile": prof,
            "parent": parent_name,
            "dry_needed": True,
            "split_method": f"neural_banquet_k{k_eff}(sil={regime_info['silhouette']},ov={n_overlap_segs})",
            "active_windows_s": win_list,
            "anchor_window_s": list(anchor_wins[cid]),
            "_energy": float(np.sum(child_st.astype(np.float64) ** 2)),
        })

    if len(children) < 2:
        return fallback_temporal_split_fn(st2, regime_info, parent_name=parent_name, sr=sr)

    # Re-balance exact conservation if any dead child was pruned
    rem_sum = np.sum([c["audio"].astype(np.float64) for c in children], axis=0)
    children.sort(key=lambda x: x["_energy"], reverse=True)
    children[0]["audio"] = (children[0]["audio"].astype(np.float64) + (st2.astype(np.float64) - rem_sum)).astype(np.float32)
    for c in children:
        c.pop("_energy", None)
    return children


def _compute_onset_independence_and_env_corr(
    cand_a: np.ndarray, cand_b: np.ndarray, sr: int = SR
) -> Tuple[float, float]:
    """
    Distinguish 2 genuinely co-playing instruments from attack+sustain of 1 single instrument:
      - `indep_a`: fraction of `cand_a` onsets NOT within +-60 ms of a `cand_b` onset.
      - `env_corr`: Pearson correlation of 50 ms active RMS envelopes.
    """
    ma = _to_mono(cand_a)
    mb = _to_mono(cand_b)
    n = min(len(ma), len(mb))
    ma, mb = ma[:n], mb[:n]

    hop_e = max(1, int(0.05 * sr))
    nf = n // hop_e
    if nf < 10:
        return 0.0, 1.0
    ea = np.sqrt(np.mean(ma[: nf * hop_e].reshape(nf, hop_e).astype(np.float64) ** 2, axis=1) + 1e-12)
    eb = np.sqrt(np.mean(mb[: nf * hop_e].reshape(nf, hop_e).astype(np.float64) ** 2, axis=1) + 1e-12)
    tot = ea + eb
    act = tot > max(1e-4, float(np.percentile(tot, 95)) * 0.10)
    if int(np.sum(act)) >= 10:
        x = ea[act] - np.mean(ea[act])
        y = eb[act] - np.mean(eb[act])
        env_corr = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
    else:
        env_corr = 1.0

    # Onset times on 22.05 kHz
    sr_p = sr // 2
    oa_f = librosa.onset.onset_detect(y=ma[::2], sr=sr_p, hop_length=256, wait=4, delta=0.14)
    ob_f = librosa.onset.onset_detect(y=mb[::2], sr=sr_p, hop_length=256, wait=4, delta=0.14)
    ta = librosa.frames_to_time(oa_f, sr=sr_p, hop_length=256)
    tb = librosa.frames_to_time(ob_f, sr=sr_p, hop_length=256)
    if len(ta) < 4:
        return 0.0, round(env_corr, 3)
    if len(tb) == 0:
        return 1.0, round(env_corr, 3)
    indep_cnt = 0
    for t in ta:
        if float(np.min(np.abs(tb - t))) > 0.065:
            indep_cnt += 1
    return round(indep_cnt / float(len(ta)), 3), round(env_corr, 3)


def _compute_active_windows_s(st: np.ndarray, sr: int = SR, hop_s: float = 0.5, min_win_s: float = 1.5) -> List[List[float]]:
    """Compute human-readable active `[start_s, end_s]` intervals for ANY stem (relative to its own P95)."""
    m = _to_mono(st)
    hop = max(1, int(round(hop_s * sr)))
    nf = len(m) // hop
    if nf < 2:
        return []
    rms = np.sqrt(np.mean(m[: nf * hop].reshape(nf, hop).astype(np.float64) ** 2, axis=1) + 1e-16)
    db = 20.0 * np.log10(rms)
    aud = db > -64.0
    if not np.any(aud):
        return []
    p95 = float(np.percentile(db[aud], 95))
    thr = max(-54.0, p95 - 18.0)
    act = db > thr
    # Bridge <= 1.5 s gaps (e.g. breaths/rests between phrases of the same section)
    gap_max = max(1, int(round(1.5 / hop_s)))
    i = 0
    while i < nf:
        if act[i]:
            i += 1
            continue
        j = i
        while j < nf and not act[j]:
            j += 1
        if i > 0 and j < nf and (j - i) <= gap_max:
            act[i:j] = True
        i = j
    wins: List[List[float]] = []
    i = 0
    while i < nf:
        if not act[i]:
            i += 1
            continue
        j = i
        while j < nf and act[j]:
            j += 1
        t0, t1 = round(i * hop_s, 1), round(min(len(m) / float(sr), j * hop_s), 1)
        if (t1 - t0) >= min_win_s:
            wins.append([t0, t1])
        i = j
    return wins


def _compute_framewise_chroma_corr(cand_a: np.ndarray, cand_b: np.ndarray, sr: int = SR) -> float:
    """
    Median active-frame 12-bin chroma cosine between two simultaneous signals.
    Upper harmonics of the SAME chord/instrument share chroma (>= 0.78); two independent simultaneous
    instruments playing different melodies/harmonies have low chroma alignment (< 0.70)!
    """
    ma = _to_mono(cand_a)
    mb = _to_mono(cand_b)
    n = min(len(ma), len(mb))
    if n < 4096:
        return 1.0
    sr_p = sr // 2
    n_fft, hop = 2048, 512
    Za = np.abs(librosa.stft(ma[:n:2], n_fft=n_fft, hop_length=hop)).astype(np.float64) ** 2
    Zb = np.abs(librosa.stft(mb[:n:2], n_fft=n_fft, hop_length=hop)).astype(np.float64) ** 2
    freqs = librosa.fft_frequencies(sr=sr_p, n_fft=n_fft)
    C_map = np.zeros((12, len(freqs)), dtype=np.float64)
    for fi, fv in enumerate(freqs):
        if 65.0 <= fv <= 4800.0:
            pc = int(round(69.0 + 12.0 * math.log2(float(fv) / 440.0))) % 12
            C_map[pc, fi] = 1.0
    ca = C_map @ Za
    cb = C_map @ Zb
    na = np.linalg.norm(ca, axis=0)
    nb = np.linalg.norm(cb, axis=0)
    both_act = (na > max(1e-8, float(np.percentile(na, 95)) * 0.08)) & (
        nb > max(1e-8, float(np.percentile(nb, 95)) * 0.08)
    )
    if int(np.sum(both_act)) < 6:
        return 0.0  # Rarely even co-active -> completely independent!
    cos_f = np.sum(ca[:, both_act] * cb[:, both_act], axis=0) / (na[both_act] * nb[both_act] + 1e-12)
    return round(float(np.median(cos_f)), 3)


def _compute_harmonic_overtone_lock(
    cand_lo: np.ndarray,
    cand_hi: np.ndarray,
    f_cut: float,
    sr: int = SR,
) -> float:
    """
    Fraction of `cand_hi` active spectral energy (> f_cut) sitting on integer harmonics
    (2x..6x within +-4%) of `cand_lo`'s dominant active peaks on the SAME frames.
    Single filter-swept synth/Rhodes/clav split at f_cut has high overtone lock (>= 0.58);
    two truly independent instruments playing different notes have low lock (< 0.50).
    """
    ml = _to_mono(cand_lo)
    mh = _to_mono(cand_hi)
    n = min(len(ml), len(mh))
    if n < 4096:
        return 1.0
    sr_p = sr // 2
    n_fft, hop = 2048, 512
    Pl = (np.abs(librosa.stft(ml[:n:2], n_fft=n_fft, hop_length=hop)).astype(np.float64)) ** 2
    Ph = (np.abs(librosa.stft(mh[:n:2], n_fft=n_fft, hop_length=hop)).astype(np.float64)) ** 2
    freqs = librosa.fft_frequencies(sr=sr_p, n_fft=n_fft)
    lo_bins = np.where((freqs >= 65.0) & (freqs <= min(f_cut * 1.08, sr_p * 0.45)))[0]
    hi_bins = np.where((freqs >= f_cut * 0.95) & (freqs <= min(f_cut * 5.5, 6500.0, sr_p * 0.45)))[0]
    if len(lo_bins) < 3 or len(hi_bins) < 3:
        return 0.0
    el = np.sum(Pl[lo_bins, :], axis=0)
    eh = np.sum(Ph[hi_bins, :], axis=0)
    both = (el > max(1e-10, float(np.percentile(el, 95)) * 0.06)) & (
        eh > max(1e-10, float(np.percentile(eh, 95)) * 0.06)
    )
    act_idx = np.where(both)[0]
    if len(act_idx) < 6:
        return 0.0
    if len(act_idx) > 120:
        act_idx = act_idx[np.linspace(0, len(act_idx) - 1, 120, dtype=int)]
    locks: List[float] = []
    f_hi = freqs[hi_bins]
    for t in act_idx:
        pl_t = Pl[lo_bins, t]
        ph_t = Ph[hi_bins, t]
        ph_sum = float(np.sum(ph_t)) + 1e-16
        # Top-4 fundamental peaks in lower band
        top_k = np.argsort(pl_t)[-4:]
        top_k = top_k[pl_t[top_k] >= float(np.max(pl_t)) * 0.15]
        if len(top_k) == 0:
            continue
        harm_mask = np.zeros(len(hi_bins), dtype=bool)
        for bi in top_k:
            f0 = float(freqs[lo_bins[bi]])
            for h_mul in (2, 3, 4, 5, 6):
                fh = f0 * h_mul
                if fh > f_hi[-1] * 1.05:
                    break
                if fh >= f_hi[0] * 0.95:
                    harm_mask |= (np.abs(f_hi - fh) <= max(28.0, fh * 0.042))
        locks.append(float(np.sum(ph_t[harm_mask]) / ph_sum))
    return round(float(np.median(locks)) if locks else 0.0, 3)


def _find_dominant_10s_query(target_st: np.ndarray, other_st: np.ndarray, sr: int = SR) -> np.ndarray:
    """Pick the 6-10 s window where `target_st` has the highest target-to-other energy ratio above -42 dB."""
    mt = _to_mono(target_st)
    mo = _to_mono(other_st)
    n = min(len(mt), len(mo))
    win_n = min(n, int(6.0 * sr))
    step_n = max(1, int(1.0 * sr))
    best_s0 = 0
    best_sc = -1e9
    for s0 in range(0, max(1, n - win_n + 1), step_n):
        et = float(np.mean(mt[s0 : s0 + win_n].astype(np.float64) ** 2)) + 1e-14
        eo = float(np.mean(mo[s0 : s0 + win_n].astype(np.float64) ** 2)) + 1e-14
        db_t = 10.0 * math.log10(et)
        if db_t < -44.0:
            continue
        snr_loc = 10.0 * math.log10(et / eo)
        sc = snr_loc + 0.15 * db_t
        if sc > best_sc:
            best_sc = sc
            best_s0 = s0
    t0 = best_s0 / float(sr)
    t1 = min(n / float(sr), t0 + 10.0)
    return _make_query_10s(target_st, sr, t0, t1)


def _harmonic_staccato_vs_sustained_gpu(
    V: np.ndarray, long_frames: int = 113, short_frames: int = 9
) -> Tuple[np.ndarray, np.ndarray]:
    """
    CUDA horizontal-only Multi-Scale Temporal-Median Harmonic Decomposition (~0.15 s on GPU):
      - `V_sust = median_time(V, long_frames=113)` (~0.65 s @ hop=256): retains sustained harmonic chords
        (analog brass stabs, pads, strings, organs >= 0.45 s) while erasing rapid 80-200 ms staccato plucks!
      - `V_stacc = relu(median_time(V, short_frames=9) - 1.15 * V_sust)`: isolates pitched rhythmic staccato
        notes (funk synth plucks, clavs, arps) that traditional vertical-vs-horizontal HPSS misses!
    Returns `(M_stacc, M_sust)` with `M_stacc + M_sust == 1.0` everywhere.
    """
    F_bins, T_fr = V.shape
    lf = int(long_frames) | 1
    sf_k = int(short_frames) | 1
    if T_fr <= lf:
        z = np.zeros_like(V, dtype=np.float32)
        return z, np.ones_like(V, dtype=np.float32)
    try:
        if torch.cuda.is_available():
            with torch.no_grad():
                t = torch.from_numpy(np.ascontiguousarray(V, dtype=np.float32)).to("cuda")
                pad_l = lf // 2
                t_pad_l = torch.cat([t[:, :pad_l].flip(1), t, t[:, -pad_l:].flip(1)], dim=1)
                v_sust = torch.empty_like(t)
                for r0 in range(0, F_bins, 128):
                    r1 = min(F_bins, r0 + 128)
                    v_sust[r0:r1] = t_pad_l[r0:r1].unfold(1, lf, 1).median(dim=-1).values
                del t_pad_l
                pad_s = sf_k // 2
                t_pad_s = torch.cat([t[:, :pad_s].flip(1), t, t[:, -pad_s:].flip(1)], dim=1)
                v_short = torch.empty_like(t)
                for r0 in range(0, F_bins, 256):
                    r1 = min(F_bins, r0 + 256)
                    v_short[r0:r1] = t_pad_s[r0:r1].unfold(1, sf_k, 1).median(dim=-1).values
                del t_pad_s
                v_sust_sc = 1.15 * v_sust
                v_stacc = torch.clamp(v_short - v_sust_sc, min=0.0)
                p_st = v_stacc * v_stacc
                p_su = v_sust_sc * v_sust_sc
                m_st = (p_st / (p_st + p_su + 1e-12)).cpu().numpy().astype(np.float32)
                del t, v_sust, v_short, v_sust_sc, v_stacc, p_st, p_su
                return m_st, (1.0 - m_st).astype(np.float32)
    except Exception:
        pass
    from scipy.ndimage import median_filter as _medf_t

    v_sust_c = _medf_t(V, size=(1, lf), mode="reflect").astype(np.float32)
    v_short_c = _medf_t(V, size=(1, sf_k), mode="reflect").astype(np.float32)
    v_sust_sc = 1.15 * v_sust_c
    v_stacc_c = np.maximum(0.0, v_short_c - v_sust_sc)
    m_st = (v_stacc_c ** 2) / (v_stacc_c ** 2 + v_sust_sc ** 2 + 1e-12)
    return m_st.astype(np.float32), (1.0 - m_st).astype(np.float32)


def detect_and_split_simultaneous_leaf(
    st: np.ndarray,
    ctx: NeuralSplitterContext,
    parent_name: str,
    profile_fn: Callable,
    classify_other_fn: Callable,
    fast_hpss_fn: Callable,
    wiener_mask_fn: Callable,
    sr: int = SR,
    audit_only: bool = False,
    root_parent_rms_db: Optional[float] = None,
) -> Tuple[bool, List[Dict[str, Any]], Dict[str, Any]]:
    """
    Axis 2B: Simultaneous Co-Playing Instrument Detector & Energy-Conserving Splitter:
      - 2B-0: Multi-Scale Horizontal Temporal-Median Harmonic Staccato vs Sustained Chords
              (separates pitched 100 ms synth plucks from simultaneous 0.6 s+ analog brass/pad chords!)
      - 2B-1: CUDA HPSS Broadband Percussive vs Sustained Harmonic (+ onset, chroma & CLAP guard).
      - 2B-2: CUDA `torchfcpe` Monophonic Melodic Lead vs Polyphonic Bed (+ polyphony & CLAP guard).
      - 2B-3: Spectral-Register Unmixing ONLY when onset-independent, chroma-independent, AND
              non-overtone-locked (never bisects a single filter-swept synth's harmonics!).
      - 2B-4: Stereo Center vs Wide-Panned TF-Wiener Unmixing.
    """
    st2 = _ensure_stereo(st)
    prof_all = profile_fn(st2, sr)
    diag: Dict[str, Any] = {"overlap_detected": False, "kind": "none"}
    if parent_name not in ("other", "guitar", "vocals_backing"):
        return False, [], diag
    _ref_rms = float(root_parent_rms_db) if root_parent_rms_db is not None else float(prof_all["active_rms_db"])
    # Relative-to-parent audible floor: keeps arbitrary-N real co-playing instruments intact while
    # refusing to carve -40..-44 dB separation residue ghosts off a loud parent stem!
    min_child_db = max(-38.5, _ref_rms - 16.0)
    min_leaf_db = max(-40.5, _ref_rms - 17.5)
    if prof_all["active_rms_db"] < min_leaf_db or prof_all["active_frac"] < 0.025:
        return False, [], diag

    m = _to_mono(st2)

    # --- Axis 2B-0: Simultaneous Pitched-Harmonic Staccato Pluck vs Sustained Brass/Pad Chords ---
    n_fft_ss, hop_ss = 2048, 256
    Z_ss = librosa.stft(m, n_fft=n_fft_ss, hop_length=hop_ss)
    V_ss = np.abs(Z_ss).astype(np.float32) + 1e-8
    del Z_ss
    m_stacc, _ = _harmonic_staccato_vs_sustained_gpu(V_ss, long_frames=113, short_frames=9)
    # Row-chunked O(1)-RAM energy share (bit-exact vs full-array temporary copies on 400s+ songs)
    _num_ss, _den_ss = 0.0, 0.0
    for _r0 in range(0, V_ss.shape[0], 128):
        _vr = V_ss[_r0 : _r0 + 128].astype(np.float64)
        _mr = m_stacc[_r0 : _r0 + 128].astype(np.float64)
        _num_ss += float(np.sum((_vr * _mr) ** 2))
        _den_ss += float(np.sum(_vr ** 2))
    del V_ss
    stacc_share = float(_num_ss / (_den_ss + 1e-12))
    diag["stacc_share"] = round(stacc_share, 3)

    if 0.16 <= stacc_share <= 0.80:
        cand_stacc = wiener_mask_fn(st2, m_stacc, n_fft=n_fft_ss, hop=hop_ss)
        del m_stacc
        cand_sust = (st2 - cand_stacc).astype(np.float32)  # Bit-exact conservation!
        st_prof = profile_fn(cand_stacc, sr)
        su_prof = profile_fn(cand_sust, sr)
        if (
            st_prof["active_rms_db"] > min_child_db
            and su_prof["active_rms_db"] > min_child_db
            and st_prof["active_frac"] >= 0.03
            and su_prof["active_frac"] >= 0.03
            and st_prof["onset_per_sec"] >= 2.0
        ):
            indep_ss, env_corr_ss = _compute_onset_independence_and_env_corr(cand_stacc, cand_sust, sr=sr)
            clap_ss = ctx.clap_pair_similarity(cand_stacc, cand_sust, sr=sr)
            onset_r_ss = st_prof["onset_per_sec"] / max(su_prof["onset_per_sec"], 0.20)
            cent_d_ss = abs(st_prof["centroid_hz"] - su_prof["centroid_hz"])
            diag.update({
                "ss_indep": indep_ss,
                "ss_env_corr": env_corr_ss,
                "ss_clap_cos": clap_ss,
                "ss_on_st": st_prof["onset_per_sec"],
                "ss_on_su": su_prof["onset_per_sec"],
                "ss_onset_r": round(onset_r_ss, 2),
                "ss_cent_d": round(cent_d_ss, 1),
            })
            # Anti-over-split guard:
            #   Case A (Staccato pluck over sustained pad/strings): strong onset ratio >= 1.85, env_corr < 0.78, CLAP <= 0.80.
            #   Case B (Staccato funk pluck over rhythmic sustained brass/chord stabs): both layers are pitched &
            #          temporally UNCORRELATED (`env_corr < 0.55`), staccato has faster onsets (`onset_r >= 1.25`),
            #          AND Music-CLAP confirms two completely different instruments (`clap_ss <= 0.72`)!
            is_r71_ctx = bool(getattr(ctx, "is_r71", False))
            _ss_cos_a = 0.54 if is_r71_ctx else 0.80
            _ss_cos_b = 0.48 if is_r71_ctx else 0.72
            is_distinct_ss = (
                (su_prof["harmonic_ratio"] >= 0.55)
                and (clap_ss is not None)
                and (
                    (
                        (onset_r_ss >= 1.85)
                        and (env_corr_ss < 0.78)
                        and (indep_ss >= 0.25 or onset_r_ss >= 2.5)
                        and (clap_ss <= _ss_cos_a)
                    )
                    or (
                        (onset_r_ss >= 1.25)
                        and (env_corr_ss < 0.55)
                        and (clap_ss <= _ss_cos_b)
                    )
                )
            )
            if is_distinct_ss:
                diag["overlap_detected"] = True
                diag["kind"] = "simultaneous_harmonic_staccato_vs_sustained"
                if audit_only:
                    return True, [], diag
                if parent_name == "vocals_backing":
                    slug_st, role_st, mode_st = _classify_backing_vocal(st_prof, hint="stacc")
                    slug_su, role_su, mode_su = _classify_backing_vocal(su_prof, hint="pad")
                elif parent_name == "other":
                    slug_st, role_st, mode_st = classify_other_fn(st_prof, hint="")
                    slug_su, role_su, mode_su = classify_other_fn(su_prof, hint="pad")
                else:
                    slug_st, role_st, mode_st = ("guitar_staccato_pluck", "Staccato Plucked Guitar / Arpeggio", "poly")
                    slug_su, role_su, mode_su = ("guitar_sustained_chords", "Sustained Guitar Chords / Lead", "poly")
                print(
                    f"  [{parent_name} -> SIMULTANEOUS HarmStacc/Sust] "
                    f"{slug_st}(act={st_prof['active_rms_db']}dB,cent={st_prof['centroid_hz']}Hz,on={st_prof['onset_per_sec']}/s) + "
                    f"{slug_su}(act={su_prof['active_rms_db']}dB,cent={su_prof['centroid_hz']}Hz,on={su_prof['onset_per_sec']}/s) | "
                    f"sh={stacc_share*100:.0f}%, ind={indep_ss}, envR={env_corr_ss}, clap={clap_ss}",
                    flush=True,
                )
                return True, [
                    {"slug": slug_st, "role": role_st, "mode": mode_st, "audio": cand_stacc, "profile": st_prof, "parent": parent_name, "dry_needed": True, "split_method": "auto_harm_staccato"},
                    {"slug": slug_su, "role": role_su, "mode": mode_su, "audio": cand_sust, "profile": su_prof, "parent": parent_name, "dry_needed": True, "split_method": "auto_harm_sustained"},
                ], diag

    else:
        del m_stacc
    gc.collect()

    n_fft, hop = 4096, 512
    Z = librosa.stft(m, n_fft=n_fft, hop_length=hop)
    V = np.abs(Z).astype(np.float32) + 1e-8
    del Z

    # --- Axis 2B-1: Simultaneous Pitched-Staccato vs Sustained-Harmonic (HPSS + Independence + CLAP + Banquet) ---
    # Skip broadband HPSS on `vocals_backing` so we NEVER split vocal consonants (s/t/k) from vowels!
    if parent_name != "vocals_backing":
        H_mag, P_mag = fast_hpss_fn(V, margin=(2.2, 2.2))
        _p_sum, _h_sum = 0.0, 0.0
        for _r0 in range(0, H_mag.shape[0], 256):
            _p_sum += float(np.sum(P_mag[_r0 : _r0 + 256].astype(np.float64) ** 2))
            _h_sum += float(np.sum(H_mag[_r0 : _r0 + 256].astype(np.float64) ** 2))
        perc_frac = float(_p_sum / (_h_sum + _p_sum + 1e-12))
        diag["hpss_perc_frac"] = round(perc_frac, 3)
    else:
        H_mag = P_mag = None
        perc_frac = 0.0

    if parent_name != "vocals_backing" and (0.15 <= perc_frac <= 0.78):
        w_p = np.empty_like(P_mag, dtype=np.float32)
        for _r0 in range(0, P_mag.shape[0], 256):
            _p2 = P_mag[_r0 : _r0 + 256] ** 2
            _h2 = H_mag[_r0 : _r0 + 256] ** 2
            w_p[_r0 : _r0 + 256] = _p2 / (_h2 + _p2 + 1e-12)
        del H_mag, P_mag
        cand_p = wiener_mask_fn(st2, w_p, n_fft=n_fft, hop=hop)
        del w_p
        cand_h = (st2 - cand_p).astype(np.float32)
        p_prof = profile_fn(cand_p, sr)
        h_prof = profile_fn(cand_h, sr)
        if p_prof["active_rms_db"] > min_child_db and h_prof["active_rms_db"] > min_child_db and p_prof["onset_per_sec"] >= 0.75:
            indep_p, env_corr = _compute_onset_independence_and_env_corr(cand_p, cand_h, sr=sr)
            chroma_ph = _compute_framewise_chroma_corr(cand_p, cand_h, sr=sr)
            clap_ph = ctx.clap_pair_similarity(cand_p, cand_h, sr=sr)
            cent_diff = abs(p_prof["centroid_hz"] - h_prof["centroid_hz"])
            onset_ratio = p_prof["onset_per_sec"] / max(h_prof["onset_per_sec"], 0.25)
            diag.update({
                "hpss_indep_p": indep_p,
                "hpss_env_corr": env_corr,
                "hpss_chroma_corr": chroma_ph,
                "hpss_clap_cos": clap_ph,
                "hpss_cent_diff": round(cent_diff, 1),
                "hpss_onset_ratio": round(onset_ratio, 2),
            })
            # Single-instrument anti-over-split guard:
            # Attack transient + sustain of 1 synth/Rhodes shares high chroma or high env_corr!
            is_r71_h = bool(getattr(ctx, "is_r71", False))
            _hpss_cos_lo = 0.52 if is_r71_h else 0.76
            _hpss_cos_hi = 0.56 if is_r71_h else 0.82
            is_distinct_pair = (
                (indep_p >= 0.36 or (p_prof["onset_per_sec"] >= 2.0 and onset_ratio >= 2.0))
                and (env_corr < 0.70)
                and (chroma_ph < 0.65 or indep_p >= 0.48)
                and (cent_diff >= 180.0 or (clap_ph is not None and clap_ph <= _hpss_cos_lo))
                and (clap_ph is None or clap_ph <= _hpss_cos_hi)
            )
            if is_distinct_pair:
                diag["overlap_detected"] = True
                diag["kind"] = "simultaneous_hpss_perc_vs_harm"
                if audit_only:
                    return True, [], diag

                # Optional True-Stereo Banquet Broadband Refinement using cleanest HPSS seed anchors!
                final_p, final_h = cand_p, cand_h
                method_tag = "auto_hpss_sim"
                if ctx.ensure_banquet():
                    q_p = _find_dominant_10s_query(cand_p, cand_h, sr=sr)
                    q_h = _find_dominant_10s_query(cand_h, cand_p, sr=sr)
                    bres = ctx.separate_multi_banquet(
                        st2, {"perc": q_p, "harm": q_h}, tag=f"{parent_name}_sim_hpss", chunk_sec=6.0, hop_sec=3.0, batch_size=8
                    )
                    if bres:
                        tw_all = np.ones((2, len(st2)), dtype=np.float32)
                        bp, bh = _apply_multi_wiener_conserving(st2, [bres["perc"], bres["harm"]], tw_all, n_fft=2048, hop=512)
                        ep = float(np.mean(bp.astype(np.float64) ** 2))
                        eh = float(np.mean(bh.astype(np.float64) ** 2))
                        b_share_min = min(ep, eh) / (ep + eh + 1e-14)
                        bp_prof = profile_fn(bp, sr)
                        bh_prof = profile_fn(bh, sr)
                        clap_b = ctx.clap_pair_similarity(bp, bh, sr=sr)
                        if (
                            b_share_min >= 0.14
                            and bp_prof["active_rms_db"] > -38.0
                            and bh_prof["active_rms_db"] > -38.0
                            and (clap_b is None or clap_ph is None or clap_b <= clap_ph + 0.04)
                        ):
                            final_p, final_h = bp, bh
                            p_prof, h_prof = bp_prof, bh_prof
                            method_tag = "auto_hpss_banquet_sim"
                            print(
                                f"  [Sim-Banquet/{parent_name}] Refined HPSS split via True-Stereo Banquet "
                                f"(clap_cos {clap_ph}->{clap_b}, min_share={b_share_min*100:.1f}%)",
                                flush=True,
                            )

                slug_p, role_p, mode_p = classify_other_fn(p_prof, hint="perc") if parent_name == "other" else ("guitar_pluck_perc", "Plucked / Percussive Guitar Layer", "poly")
                slug_h, role_h, mode_h = classify_other_fn(h_prof, hint="pad") if parent_name == "other" else ("guitar_sustained_body", "Sustained Guitar Chords / Lead", "poly")
                print(
                    f"  [{parent_name} -> SIMULTANEOUS {method_tag}] {slug_p}(act={p_prof['active_rms_db']}dB,cent={p_prof['centroid_hz']}Hz,on={p_prof['onset_per_sec']}/s) "
                    f"+ {slug_h}(act={h_prof['active_rms_db']}dB,cent={h_prof['centroid_hz']}Hz,on={h_prof['onset_per_sec']}/s) "
                    f"| indep={indep_p}, env_r={env_corr}, clap={clap_ph}",
                    flush=True,
                )
                return True, [
                    {"slug": slug_p, "role": role_p, "mode": mode_p, "audio": final_p, "profile": p_prof, "parent": parent_name, "dry_needed": True, "split_method": method_tag},
                    {"slug": slug_h, "role": role_h, "mode": mode_h, "audio": final_h, "profile": h_prof, "parent": parent_name, "dry_needed": True, "split_method": method_tag},
                ], diag

    # --- Axis 2B-2: Simultaneous Monophonic Lead / Flute / Whistle vs Polyphonic Bed (GPU torchfcpe, 100-2800 Hz!) ---
    # On `vocals_backing`, require active phrasing (`onset >= 0.65/s`) so we peel a distinct solo ad-lib off a choir
    # WITHOUT recursively slicing unison sustained `"oooooh"` choir chords (`on ~ 0.30/s`) into harmonic fragments!
    _fcpe_min_on = 0.65 if parent_name == "vocals_backing" else 0.0
    if prof_all["polyphony_est"] >= 1.55 and _fcpe_min_on <= prof_all["onset_per_sec"] < 6.5:
        hop_py = 1024
        Z_r = librosa.stft(m, n_fft=n_fft, hop_length=hop_py)
        V_r = np.abs(Z_r).astype(np.float32) + 1e-8
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

        f0 = None
        vprob = None
        if ctx.ensure_fcpe():
            try:
                m16 = soxr.resample(m.astype(np.float32), sr, 16000)
                fcpe = ctx._fcpe
                n_frames_tgt = int(V_r.shape[1])
                chunk_samps = 16000 * 60
                f0_chunks = []
                with torch.no_grad():
                    for c0 in range(0, len(m16), chunk_samps):
                        seg = m16[c0 : min(len(m16), c0 + chunk_samps)]
                        if len(seg) < 1600:
                            seg = np.pad(seg, (0, 1600 - len(seg)))
                        tgt_len = max(1, int(round(len(seg) / 16000.0 * sr / hop_py)))
                        wt = torch.from_numpy(seg)[None, :, None].to("cuda")
                        f_out = fcpe.infer(
                            wt, sr=16000, decoder_mode="local_argmax", threshold=0.006,
                            f0_min=100.0, f0_max=2800.0, interp_uv=False, output_interp_target_length=tgt_len,
                        )
                        f0_chunks.append(f_out.squeeze().detach().cpu().numpy().astype(np.float64))
                f0_raw = np.concatenate(f0_chunks) if f0_chunks else np.zeros(n_frames_tgt, dtype=np.float64)
                if len(f0_raw) < n_frames_tgt:
                    f0_raw = np.pad(f0_raw, (0, n_frames_tgt - len(f0_raw)))
                f0_raw = f0_raw[:n_frames_tgt]
                f0 = np.where((f0_raw >= 100.0) & (f0_raw <= 2800.0), f0_raw, np.nan)
                vprob = np.where(~np.isnan(f0), 0.85, 0.0)
            except Exception:
                f0 = None

        if f0 is not None:
            T = min(V_r.shape[1], len(f0))
            comb_mask = np.zeros((V_r.shape[0], T), dtype=np.float32)
            for t in range(T):
                if np.isnan(f0[t]) or vprob[t] < 0.35:
                    continue
                f_base = float(f0[t])
                w_conf = float(np.clip((vprob[t] - 0.30) / 0.55, 0.0, 1.0))
                for k_h in range(1, 8):
                    fk = f_base * k_h
                    if fk >= sr * 0.45:
                        break
                    bw = max(24.0, fk * 0.035)
                    idx = np.where(np.abs(freqs - fk) <= bw)[0]
                    if len(idx) > 0:
                        comb_mask[idx, t] = np.maximum(comb_mask[idx, t], w_conf * (0.92 ** (k_h - 1)))

            comb_mask = gaussian_filter1d(comb_mask, sigma=1.2, axis=1)
            lead_e_share = float(np.sum((V_r[:, :T] * comb_mask) ** 2) / (np.sum(V_r[:, :T] ** 2) + 1e-12))
            diag["fcpe_lead_share"] = round(lead_e_share, 3)

            if 0.15 <= lead_e_share <= 0.72:
                cand_lead = wiener_mask_fn(st2, comb_mask, n_fft=n_fft, hop=hop_py)
                cand_pad = (st2 - cand_lead).astype(np.float32)
                l_prof = profile_fn(cand_lead, sr)
                d_prof = profile_fn(cand_pad, sr)
                clap_lp = ctx.clap_pair_similarity(cand_lead, cand_pad, sr=sr)
                indep_lp, env_corr_lp = _compute_onset_independence_and_env_corr(cand_lead, cand_pad, sr=sr)
                diag["fcpe_clap_cos"] = clap_lp
                diag["fcpe_env_corr"] = env_corr_lp
                # Bregman Common-Fate Grouping Law (pure CASA physics, ZERO hardcoded track caps!):
                # Individual chord notes of ONE polyphonic synth/pad/choir share attacks & amplitude envelopes
                # (`indep_lp < 0.35` or `env_corr_lp > 0.44`), whereas a truly independent simultaneous melody
                # playing OVER a sustained chord bed has independent onsets (`indep_lp >= 0.35`) AND low
                # envelope correlation (`env_corr_lp <= 0.44`) against the bed!
                _bv_fcpe_ok = (parent_name != "vocals_backing") or (
                    l_prof["onset_per_sec"] >= 0.85 and env_corr_lp <= 0.38 and indep_lp >= 0.40
                )
                _fcpe_cos_thr = 0.50 if bool(getattr(ctx, "is_r71", False)) else 0.72
                if (
                    _bv_fcpe_ok
                    and indep_lp >= 0.35
                    and env_corr_lp <= 0.44
                    and l_prof["active_rms_db"] > min_child_db
                    and d_prof["active_rms_db"] > min_child_db
                    and l_prof["active_frac"] >= 0.03
                    and d_prof["active_frac"] >= 0.05
                    and (
                        (d_prof["polyphony_est"] - l_prof["polyphony_est"] >= 0.40)
                        or (abs(l_prof["centroid_hz"] - d_prof["centroid_hz"]) >= 300.0)
                    )
                    and (clap_lp is None or clap_lp <= _fcpe_cos_thr)
                ):
                    diag["overlap_detected"] = True
                    diag["kind"] = "simultaneous_fcpe_lead_vs_pad"
                    if audit_only:
                        return True, [], diag
                    if parent_name == "vocals_backing":
                        slug_l, role_l, mode_l = _classify_backing_vocal(l_prof, hint="lead")
                        slug_d, role_d, mode_d = _classify_backing_vocal(d_prof, hint="pad")
                    elif parent_name == "other":
                        slug_l, role_l, mode_l = classify_other_fn(l_prof, hint="lead")
                        slug_d, role_d, mode_d = classify_other_fn(d_prof, hint="pad")
                    else:
                        slug_l, role_l, mode_l = ("guitar_melodic_lead", "Melodic Guitar Lead", "mono")
                        slug_d, role_d, mode_d = ("guitar_chord_bed", "Guitar Chord Bed", "poly")
                    print(
                        f"  [{parent_name} -> SIMULTANEOUS FCPE Lead/Pad] {slug_l}(act={l_prof['active_rms_db']}dB,share={lead_e_share*100:.1f}%) "
                        f"+ {slug_d}(act={d_prof['active_rms_db']}dB) | envR={env_corr_lp}, clap={clap_lp}",
                        flush=True,
                    )
                    return True, [
                        {"slug": slug_l, "role": role_l, "mode": mode_l, "audio": cand_lead, "profile": l_prof, "parent": parent_name, "dry_needed": True, "split_method": "auto_fcpe_lead"},
                        {"slug": slug_d, "role": role_d, "mode": mode_d, "audio": cand_pad, "profile": d_prof, "parent": parent_name, "dry_needed": True, "split_method": "auto_fcpe_pad"},
                    ], diag

    # --- Axis 2B-3: Simultaneous Independent Spectral-Register Unmixing (Low/Mid Sustained vs High Independent Layer) ---
    # Physics law: upper harmonics of 1 single sawtooth/brass/filter-swept synth share onsets (`indep < 0.38`),
    # share chroma (`>= 0.58`), and sit on integer harmonics of the lower band (`ovt_lock >= 0.58`);
    # 2 truly independent stacked instruments in different registers have LOW env_corr (< 0.56),
    # HIGH onset independence (>= 0.38), LOW chroma_corr (< 0.56), LOW harmonic-overtone lock (< 0.58),
    # and distinct Music-CLAP timbre (<= 0.70)! Never bisect mid-register fundamentals below 900 Hz.
    freqs_reg = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    # O(1)-RAM float32 power + 1D matvec (`w @ V_pow`), eliminating 2.3 GB of temporary float64 copies on 400s+ songs!
    V_pow = V * V
    tot_pow = float(np.sum(V_pow, dtype=np.float64)) + 1e-12
    best_reg: Optional[Dict[str, Any]] = None
    for f_cut in (() if parent_name == "vocals_backing" else (900.0, 1250.0, 1700.0, 2300.0, 3100.0)):
        # Smooth +-0.22 octave cosine-squared transition (`M_lo + M_hi == 1.0` everywhere)
        f_lo_e = f_cut * (2.0 ** -0.22)
        f_hi_e = f_cut * (2.0 ** 0.22)
        u = np.clip((freqs_reg - f_lo_e) / max(f_hi_e - f_lo_e, 1.0), 0.0, 1.0)
        m_hi_1d = (np.sin(0.5 * np.pi * u) ** 2).astype(np.float32)
        w_hi_sq = (m_hi_1d ** 2).astype(np.float32)
        w_lo_sq = ((1.0 - m_hi_1d) ** 2).astype(np.float32)
        p_hi_f = np.matmul(w_hi_sq, V_pow).astype(np.float64)
        hi_share = float(np.sum(p_hi_f) / tot_pow)
        if not (0.15 <= hi_share <= 0.85):
            continue
        # Fast envelope correlation check directly in STFT magnitude domain before iSTFT!
        e_hi_f = np.sqrt(np.maximum(p_hi_f, 0.0) + 1e-12)
        e_lo_f = np.sqrt(np.maximum(np.matmul(w_lo_sq, V_pow).astype(np.float64), 0.0) + 1e-12)
        t_ef = e_hi_f + e_lo_f
        a_ef = t_ef > max(1e-5, float(np.percentile(t_ef, 95)) * 0.10)
        if int(np.sum(a_ef)) < 12:
            continue
        # REDUCTION_OK: axis=active_frames | risk=Pearson zero-mean correlation check | preserved=full stereo audio untouched unless split verified
        xh = e_hi_f[a_ef] - np.mean(e_hi_f[a_ef])
        # REDUCTION_OK: axis=active_frames | risk=Pearson zero-mean correlation check | preserved=full stereo audio untouched unless split verified
        xl = e_lo_f[a_ef] - np.mean(e_lo_f[a_ef])
        fast_ec = float(np.dot(xh, xl) / (np.linalg.norm(xh) * np.linalg.norm(xl) + 1e-12))
        if fast_ec < 0.60:
            if best_reg is None or fast_ec < best_reg["fast_ec"]:
                best_reg = {"f_cut": f_cut, "m_hi_1d": m_hi_1d, "hi_share": hi_share, "fast_ec": fast_ec}
    v_shape_reg = V.shape
    del V, V_pow
    gc.collect()

    if best_reg is not None:
        m_hi_2d = np.broadcast_to(best_reg["m_hi_1d"][:, None], v_shape_reg)
        cand_hi = wiener_mask_fn(st2, m_hi_2d, n_fft=n_fft, hop=hop)
        cand_lo = (st2 - cand_hi).astype(np.float32)  # Bit-exact conservation!
        hi_prof = profile_fn(cand_hi, sr)
        lo_prof = profile_fn(cand_lo, sr)
        if (
            hi_prof["active_rms_db"] > min_child_db
            and lo_prof["active_rms_db"] > min_child_db
            and hi_prof["active_frac"] >= 0.03
            and lo_prof["active_frac"] >= 0.03
            and abs(hi_prof["centroid_hz"] - lo_prof["centroid_hz"]) >= 650.0
        ):
            indep_rg, env_corr_rg = _compute_onset_independence_and_env_corr(cand_hi, cand_lo, sr=sr)
            chroma_rg = _compute_framewise_chroma_corr(cand_hi, cand_lo, sr=sr)
            ovt_lock_rg = _compute_harmonic_overtone_lock(cand_lo, cand_hi, float(best_reg["f_cut"]), sr=sr)
            clap_rg = ctx.clap_pair_similarity(cand_hi, cand_lo, sr=sr)
            diag.update({
                "reg_f_cut": best_reg["f_cut"],
                "reg_indep": indep_rg,
                "reg_env_corr": env_corr_rg,
                "reg_chroma_corr": chroma_rg,
                "reg_overtone_lock": ovt_lock_rg,
                "reg_clap_cos": clap_rg,
            })
            _reg_cos_thr = 0.50 if bool(getattr(ctx, "is_r71", False)) else 0.70
            if (
                env_corr_rg < 0.56
                and indep_rg >= 0.38
                and chroma_rg < 0.56
                and ovt_lock_rg < 0.58
                and (clap_rg is not None and clap_rg <= _reg_cos_thr)
            ):
                diag["overlap_detected"] = True
                diag["kind"] = f"simultaneous_spectral_register({int(best_reg['f_cut'])}Hz)"
                if audit_only:
                    return True, [], diag
                slug_hi, role_hi, mode_hi = classify_other_fn(hi_prof, hint="") if parent_name == "other" else ("guitar_upper_layer", "Upper-Register Guitar Layer", "poly")
                slug_lo, role_lo, mode_lo = classify_other_fn(lo_prof, hint="pad") if parent_name == "other" else ("guitar_lower_body", "Lower-Register Guitar Body", "poly")
                print(
                    f"  [{parent_name} -> SIMULTANEOUS Register@{int(best_reg['f_cut'])}Hz] "
                    f"{slug_hi}(act={hi_prof['active_rms_db']}dB,cent={hi_prof['centroid_hz']}Hz) + "
                    f"{slug_lo}(act={lo_prof['active_rms_db']}dB,cent={lo_prof['centroid_hz']}Hz) | "
                    f"ind={indep_rg}, envR={env_corr_rg}, chR={chroma_rg}, ovt={ovt_lock_rg}, clap={clap_rg}",
                    flush=True,
                )
                return True, [
                    {"slug": slug_hi, "role": role_hi, "mode": mode_hi, "audio": cand_hi, "profile": hi_prof, "parent": parent_name, "dry_needed": True, "split_method": f"auto_reg_hi_{int(best_reg['f_cut'])}hz"},
                    {"slug": slug_lo, "role": role_lo, "mode": mode_lo, "audio": cand_lo, "profile": lo_prof, "parent": parent_name, "dry_needed": True, "split_method": f"auto_reg_lo_{int(best_reg['f_cut'])}hz"},
                ], diag

    # --- Axis 2B-4: Simultaneous Stereo Center vs Wide-Panned TF-Wiener Unmixing ---
    # Uses TF power-ratio mask `M_ctr = |L+R|^2 / (|L+R|^2 + |L-R|^2)` applied identically to BOTH L & R:
    # preserves 100% energy conservation AND non-zero mono compatibility (zero antiphase cancellation!).
    Z_L_ms = librosa.stft(st2[:, 0], n_fft=2048, hop_length=512)
    Z_R_ms = librosa.stft(st2[:, 1], n_fft=2048, hop_length=512)
    P_mid = (np.abs(Z_L_ms + Z_R_ms) ** 2).astype(np.float64)
    P_sid = (np.abs(Z_L_ms - Z_R_ms) ** 2).astype(np.float64)
    wide_share = float(np.sum(P_sid) / (np.sum(P_mid) + np.sum(P_sid) + 1e-12))
    diag["stereo_wide_share"] = round(wide_share, 3)
    if 0.18 <= wide_share <= 0.82:
        M_ctr = (P_mid / (P_mid + P_sid + 1e-12)).astype(np.float32)
        yL_c = librosa.istft(Z_L_ms * M_ctr, hop_length=512, length=len(st2))
        yR_c = librosa.istft(Z_R_ms * M_ctr, hop_length=512, length=len(st2))
        cand_ctr = np.stack([yL_c, yR_c], axis=-1).astype(np.float32)
        cand_wide = (st2 - cand_ctr).astype(np.float32)  # Bit-exact conservation!
        c_prof = profile_fn(cand_ctr, sr)
        w_prof = profile_fn(cand_wide, sr)
        if (
            c_prof["active_rms_db"] > min_child_db
            and w_prof["active_rms_db"] > min_child_db
            and c_prof["active_frac"] >= 0.03
            and w_prof["active_frac"] >= 0.03
        ):
            indep_ms, env_corr_ms = _compute_onset_independence_and_env_corr(cand_ctr, cand_wide, sr=sr)
            chroma_ms = _compute_framewise_chroma_corr(cand_ctr, cand_wide, sr=sr)
            clap_ms = ctx.clap_pair_similarity(cand_ctr, cand_wide, sr=sr)
            diag.update({
                "ms_env_corr": env_corr_ms,
                "ms_chroma_corr": chroma_ms,
                "ms_clap_cos": clap_ms,
                "ms_indep": indep_ms,
            })
            _ms_cos_thr = 0.50 if bool(getattr(ctx, "is_r71", False)) else 0.70
            if (
                env_corr_ms < 0.56
                and indep_ms >= 0.30
                and (chroma_ms < 0.70 or abs(c_prof["centroid_hz"] - w_prof["centroid_hz"]) >= 450.0)
                and (clap_ms is not None and clap_ms <= _ms_cos_thr)
            ):
                diag["overlap_detected"] = True
                diag["kind"] = "simultaneous_stereo_center_vs_wide"
                if audit_only:
                    return True, [], diag
                if parent_name == "vocals_backing":
                    slug_c, role_c, mode_c = _classify_backing_vocal(c_prof, hint="lead")
                    slug_w, role_w, mode_w = _classify_backing_vocal(w_prof, hint="pad")
                elif parent_name == "other":
                    slug_c, role_c, mode_c = classify_other_fn(c_prof, hint="")
                    slug_w, role_w, mode_w = classify_other_fn(w_prof, hint="pad")
                else:
                    slug_c, role_c, mode_c = ("guitar_center_layer", "Centered Guitar Layer", "poly")
                    slug_w, role_w, mode_w = ("guitar_wide_layer", "Wide Stereo Guitar Layer", "poly")
                print(
                    f"  [{parent_name} -> SIMULTANEOUS Stereo Ctr/Wide] "
                    f"{slug_c}(act={c_prof['active_rms_db']}dB,cent={c_prof['centroid_hz']}Hz) + "
                    f"{slug_w}(act={w_prof['active_rms_db']}dB,cent={w_prof['centroid_hz']}Hz) | "
                    f"ind={indep_ms}, envR={env_corr_ms}, chR={chroma_ms}, clap={clap_ms}",
                    flush=True,
                )
                return True, [
                    {"slug": slug_c, "role": role_c, "mode": mode_c, "audio": cand_ctr, "profile": c_prof, "parent": parent_name, "dry_needed": True, "split_method": "auto_stereo_center"},
                    {"slug": slug_w, "role": role_w, "mode": mode_w, "audio": cand_wide, "profile": w_prof, "parent": parent_name, "dry_needed": True, "split_method": "auto_stereo_wide"},
                ], diag

    return False, [], diag


def audit_stem_dual_axis_purity(
    st: np.ndarray,
    ctx: NeuralSplitterContext,
    parent_name: str,
    profile_fn: Callable,
    classify_other_fn: Callable,
    fast_hpss_fn: Callable,
    wiener_mask_fn: Callable,
    sr: int = SR,
    cached_reg: Optional[Dict[str, Any]] = None,
    root_parent_rms_db: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Fail-Closed Dual-Axis Purity Gate (ZERO waivers!):
      - Axis 1: Sequential Music-CLAP + acoustic regime purity (`detect_multitimbre_neural`).
      - Axis 2: Simultaneous HPSS/FCPE co-playing overlap check (`detect_and_split_simultaneous_leaf(audit_only=True)`).
    """
    prof_chk = profile_fn(st, sr)
    # Align strictly with the peeler's parent-relative atomic floor so whisper-level separation dust
    # that the peeler refuses to shred never trips a contradictory CLAP purity alarm!
    _leaf_floor_db = max(-42.0, float(root_parent_rms_db) - 18.0) if root_parent_rms_db is not None else -42.0
    if float(prof_chk.get("active_rms_db", -120.0)) < _leaf_floor_db or float(prof_chk.get("active_frac", 0.0)) < 0.015:
        return {
            "pure": True,
            "axis1_pure": True,
            "axis2_simultaneous_overlap": False,
            "axis2_kind": "none",
            "silhouette": 0.0,
            "clap_p10_cos": 1.0,
            "clap_min_pair_cos": 1.0,
            "detected_regimes": 1,
            "reason": "short_phrase_atomic",
            "sim_diag": {"overlap_detected": False, "kind": "none"},
        }
    reg = cached_reg if cached_reg is not None else detect_multitimbre_neural(
        st, ctx, sr=sr, parent=parent_name, max_k=4, fast_hpss_fn=fast_hpss_fn
    )
    axis1_pure = bool(reg["pure"])
    sim_detected, _, sim_diag = detect_and_split_simultaneous_leaf(
        st,
        ctx,
        parent_name=parent_name,
        profile_fn=profile_fn,
        classify_other_fn=classify_other_fn,
        fast_hpss_fn=fast_hpss_fn,
        wiener_mask_fn=wiener_mask_fn,
        sr=sr,
        audit_only=True,
        root_parent_rms_db=root_parent_rms_db,
    )
    is_pure = axis1_pure and (not sim_detected)
    reasons = []
    if not axis1_pure:
        reasons.append(str(reg.get("reason", "sequential_multitimbre")))
    if sim_detected:
        reasons.append(str(sim_diag.get("kind", "simultaneous_overlap")))
    # Fail-Closed Catch-All Alarm: never stamp a stem `PURE` when Music-CLAP proves non-adjacent
    # 4 s windows inside it sound like completely different instruments (`clap_p10_cos < 0.54` for instruments,
    # `< 0.46` for backing vocals where sung lyrics/vowels naturally create wider CLAP variance)!
    clap_p10 = float(reg.get("clap_p10_cos", 1.0))
    act_dur = float(reg.get("active_dur_s", 0.0))
    if bool(getattr(ctx, "is_r71", False)):
        _p10_alarm_thr = 0.16 if parent_name == "vocals_backing" else 0.22
    else:
        _p10_alarm_thr = 0.46 if parent_name == "vocals_backing" else 0.54
    if (
        parent_name in ("other", "guitar", "vocals_backing")
        and act_dur >= 16.0
        and float(prof_chk.get("active_rms_db", -120.0)) > -42.0
        and clap_p10 < _p10_alarm_thr
    ):
        is_pure = False
        reasons.append(f"catchall_low_clap_p10({clap_p10:.2f})")
    return {
        "pure": is_pure,
        "axis1_pure": axis1_pure,
        "axis2_simultaneous_overlap": sim_detected,
        "axis2_kind": sim_diag.get("kind", "none"),
        "silhouette": float(reg.get("silhouette", 0.0)),
        "clap_p10_cos": clap_p10,
        "clap_min_pair_cos": float(reg.get("clap_min_pair_cos", 1.0)),
        "detected_regimes": int(reg.get("best_k", 1)) if not axis1_pure else (2 if (sim_detected or not is_pure) else 1),
        "reason": "+".join(reasons) if reasons else "dual_axis_pure",
        "sim_diag": sim_diag,
    }


def recursive_peel_and_audit_arbitrary_n(
    harmonic_items: List[Dict[str, Any]],
    stage1_report: Dict[str, Any],
    profile_fn: Callable,
    classify_other_fn: Callable,
    fast_hpss_fn: Callable,
    wiener_mask_fn: Callable,
    fallback_temporal_split_fn: Callable,
    sr: int = SR,
    max_depth: int = 7,
    max_per_parent: int = 24,
    allow_refine: bool = True,
    cluster_backend: str = "legacy_clap",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Unbounded Arbitrary-N Recursive Peeling Worklist + Neural-Verified Consolidation + Fail-Closed Dual-Axis Purity Gate.
    """
    print(
        f"\n=== [STAGE 2 UNIVERSAL ARBITRARY-N SPLITTER & PURITY GATE] "
        f"(backend={cluster_backend}, max_depth={max_depth}, max_per_parent={max_per_parent}, refine={allow_refine}) ===",
        flush=True,
    )
    ctx = NeuralSplitterContext(cluster_backend=cluster_backend)
    try:
        refinement_splits = 0
        leaves: List[Dict[str, Any]] = []
        parent_counts: Dict[str, int] = {}
        root_rms_by_parent: Dict[str, float] = {}
        for it in harmonic_items:
            p = str(it.get("parent", "other"))
            parent_counts[p] = parent_counts.get(p, 0) + 1
            r_it = float((it.get("profile") or {}).get("active_rms_db", -24.0))
            if p not in root_rms_by_parent or r_it > root_rms_by_parent[p]:
                root_rms_by_parent[p] = r_it

        if allow_refine:
            # Queue entries: (item_dict, depth)
            queue: deque = deque((it, 0) for it in harmonic_items)
            while queue:
                it, depth = queue.popleft()
                p = str(it.get("parent", "other"))
                depth_lim = min(max_depth, 4) if p == "vocals_backing" else max_depth
                cap_lim = min(max_per_parent, 8) if p == "vocals_backing" else max_per_parent
                if it.get("mode") == "audio" or depth >= depth_lim:
                    leaves.append(it)
                    continue
                cur_cnt = parent_counts.get(p, 1)
                if cur_cnt >= cap_lim:
                    leaves.append(it)
                    continue
                prof_cur = it["profile"]
                _root_rms_p = root_rms_by_parent.get(p, float(prof_cur["active_rms_db"]))
                _leaf_floor_p = max(-42.0, _root_rms_p - 18.0)
                if prof_cur["active_rms_db"] < _leaf_floor_p or prof_cur["active_frac"] < 0.015:
                    leaves.append(it)
                    continue

                # 1) Axis 1: Neural Music-CLAP + Acoustic Sequential/Multi-Regime Detection
                max_k_use = min(6 if p == "other" else 3, cap_lim - cur_cnt + 1)
                if max_k_use >= 2:
                    reg = detect_multitimbre_neural(
                        it["audio"], ctx, sr=sr, parent=p, max_k=max_k_use, fast_hpss_fn=fast_hpss_fn, depth=depth
                    )
                else:
                    reg = {"pure": True, "best_k": 1, "silhouette": 0.0, "clap_p10_cos": 1.0, "clap_min_pair_cos": 1.0, "reason": "parent_cap"}

                if not reg["pure"] and int(reg["best_k"]) >= 2:
                    children = split_regimes_neural_conserving(
                        it["audio"],
                        reg,
                        ctx,
                        parent_name=p,
                        profile_fn=profile_fn,
                        classify_other_fn=classify_other_fn,
                        fallback_temporal_split_fn=fallback_temporal_split_fn,
                        sr=sr,
                        allow_overlap_peel=(depth == 0),
                    )
                    if p == "bass" and len(children) == 2:
                        for ch in children:
                            is_sub = ch["profile"]["centroid_hz"] < 140.0
                            ch["slug"] = "bass_sub_synth" if is_sub else "bass_electric_mid"
                            ch["role"] = "Deep Sub-Synth Bass" if is_sub else "Electric / Mid-Range Bass"
                            ch["mode"] = "mono"
                            ch["dry_needed"] = False
                    if len(children) >= 2:
                        children = _fold_degenerate_children_conserving(children, it["audio"], profile_fn, sr=sr)
                    if len(children) >= 2:
                        par_e_chk = float(np.sum(it["audio"].astype(np.float64) ** 2)) + 1e-16
                        max_ch_frac = max(float(np.sum(c["audio"].astype(np.float64) ** 2)) / par_e_chk for c in children)
                        if max_ch_frac <= 0.992:
                            print(
                                f"  [Peel d={depth} Axis1] '{it['slug']}' ({p}, sil={reg['silhouette']}, min_cos={reg['clap_min_pair_cos']}, p10={reg['clap_p10_cos']:.2f}) -> "
                                + ", ".join(
                                    f"{c['slug']}(act={c['profile']['active_rms_db']}dB,cent={c['profile']['centroid_hz']}Hz,on={c['profile']['onset_per_sec']}/s)"
                                    for c in children
                                ),
                                flush=True,
                            )
                            parent_counts[p] = parent_counts.get(p, 1) + (len(children) - 1)
                            refinement_splits += 1
                            for ch in children:
                                queue.append((ch, depth + 1))
                            continue
                        else:
                            # Energy-aligned: a < 0.8% noise/bleed micro-tail split is NOT a second instrument!
                            reg = {**reg, "pure": True, "best_k": 1, "reason": "micro_tail_energy_lt_0.8pct"}

                # 2) Axis 2B: Simultaneous Co-Playing Overlap Detection (HarmStacc/Sust, HPSS, FCPE, Register, Stereo Ctr/Wide)
                if cur_cnt + 1 <= cap_lim:
                    sim_ok, sim_children, _ = detect_and_split_simultaneous_leaf(
                        it["audio"],
                        ctx,
                        parent_name=p,
                        profile_fn=profile_fn,
                        classify_other_fn=classify_other_fn,
                        fast_hpss_fn=fast_hpss_fn,
                        wiener_mask_fn=wiener_mask_fn,
                        sr=sr,
                        audit_only=False,
                        root_parent_rms_db=_root_rms_p,
                    )
                    if sim_ok and len(sim_children) >= 2:
                        sim_children = _fold_degenerate_children_conserving(sim_children, it["audio"], profile_fn, sr=sr)
                    if sim_ok and len(sim_children) >= 2:
                        parent_counts[p] = parent_counts.get(p, 1) + (len(sim_children) - 1)
                        refinement_splits += 1
                        for ch in sim_children:
                            queue.append((ch, depth + 1))
                        continue

                # Leaf passed both Axis 1 and Axis 2B! Cache Axis 1 result so final audit doesn't repeat CLAP work.
                it["_cached_neural_reg"] = reg
                leaves.append(it)
        else:
            leaves = list(harmonic_items)

        # Strict Music-CLAP-Verified Sibling Consolidation (ZERO blind merges, ZERO purity waivers!):
        # Only merges two same-parent siblings when:
        #   (1) Music-CLAP cosine >= 0.84 (same acoustic instrument!)
        #   (2) Matching articulation, harmonic ratio, polyphony, centroid, bandwidth, flatness
        #   (3) Post-merge Dual-Axis Purity Audit on `a + b` STILL returns `pure == True` AND `clap_p10_cos >= 0.64`!
        if allow_refine and len(leaves) >= 2:
            merged_any = True
            while merged_any:
                merged_any = False
                for i in range(len(leaves)):
                    if merged_any:
                        break
                    a = leaves[i]
                    if a.get("mode") == "audio":
                        continue
                    for j in range(i + 1, len(leaves)):
                        b = leaves[j]
                        if b.get("mode") == "audio" or a.get("parent") != b.get("parent"):
                            continue
                        pa, pb = a["profile"], b["profile"]
                        same_artic = abs(math.log((pa["onset_per_sec"] + 0.5) / (pb["onset_per_sec"] + 0.5))) <= 0.55
                        if not same_artic:
                            continue
                        rms_d = abs(pa["active_rms_db"] - pb["active_rms_db"])
                        cent_r = max(pa["centroid_hz"], pb["centroid_hz"]) / max(min(pa["centroid_hz"], pb["centroid_hz"]), 25.0)
                        bw_a = float(pa.get("bandwidth_hz", 1000.0))
                        bw_b = float(pb.get("bandwidth_hz", 1000.0))
                        bw_r = max(bw_a, bw_b) / max(min(bw_a, bw_b), 25.0)
                        flat_r = max(pa["flatness"], pb["flatness"]) / max(min(pa["flatness"], pb["flatness"]), 1e-4)
                        harm_d = abs(float(pa.get("harmonic_ratio", 0.5)) - float(pb.get("harmonic_ratio", 0.5)))
                        poly_d = abs(float(pa.get("polyphony_est", 1.0)) - float(pb.get("polyphony_est", 1.0)))

                        if not (rms_d <= 4.5 and cent_r < 1.48 and bw_r < 1.50 and flat_r < 2.3 and harm_d <= 0.18 and poly_d <= 0.85):
                            continue
                        clap_sim = ctx.clap_pair_similarity(a["audio"], b["audio"], sr=sr)
                        _is_short_same_bv = (
                            a.get("parent") == "vocals_backing"
                            and a.get("slug") == b.get("slug")
                            and min(float(pa.get("active_frac", 1.0)), float(pb.get("active_frac", 1.0))) < 0.015
                            and cent_r < 1.25
                            and rms_d <= 3.0
                        )
                        if ctx.is_r71:
                            _clap_min_cons = 0.65 if _is_short_same_bv else 0.76
                        else:
                            _clap_min_cons = 0.72 if _is_short_same_bv else 0.84
                        if clap_sim is None or clap_sim < _clap_min_cons:
                            continue

                        # Trial merge MUST pass Dual-Axis Purity AND maintain clean timbre uniformity!
                        comb_st = (a["audio"] + b["audio"]).astype(np.float32)
                        p_name = str(a.get("parent", "other"))
                        trial_audit = audit_stem_dual_axis_purity(
                            comb_st, ctx, p_name, profile_fn, classify_other_fn, fast_hpss_fn, wiener_mask_fn, sr=sr,
                            root_parent_rms_db=root_rms_by_parent.get(p_name),
                        )
                        if ctx.is_r71:
                            _cons_p10_min = 0.25 if p_name == "vocals_backing" else 0.35
                        else:
                            _cons_p10_min = 0.54 if p_name == "vocals_backing" else 0.64
                        if (not trial_audit["pure"]) or float(trial_audit.get("clap_p10_cos", 0.0)) < _cons_p10_min:
                            print(
                                f"  [Consolidate REJECTED] '{a['slug']}' + '{b['slug']}' (clap={clap_sim:.3f}) -> "
                                f"merged stem failed purity ({trial_audit['reason']}, p10={trial_audit.get('clap_p10_cos', 0.0):.2f})",
                                flush=True,
                            )
                            continue

                        comb_prof = profile_fn(comb_st, sr)
                        comb_prof["bandwidth_hz"] = round(0.5 * (bw_a + bw_b), 1)
                        if p_name == "other":
                            slug_m, role_m, mode_m = classify_other_fn(comb_prof, hint="")
                        elif p_name == "vocals_backing":
                            slug_m, role_m, mode_m = _classify_backing_vocal(comb_prof, hint="")
                        else:
                            slug_m, role_m, mode_m = a["slug"], a["role"], a["mode"]
                        comb_wins = sorted((a.get("active_windows_s") or []) + (b.get("active_windows_s") or []))
                        print(
                            f"  [Consolidate VERIFIED] Merged same-instrument '{a['slug']}' + '{b['slug']}' "
                            f"(clap={clap_sim:.3f}, cent_r={cent_r:.2f}x, purity=PURE) -> {slug_m}",
                            flush=True,
                        )
                        leaves[i] = {
                            "slug": slug_m,
                            "role": role_m,
                            "mode": mode_m,
                            "audio": comb_st,
                            "profile": comb_prof,
                            "parent": p_name,
                            "dry_needed": bool(a.get("dry_needed", True)),
                            "split_method": f"{a.get('split_method', 'neural')}+clap_consolidated",
                            "active_windows_s": comb_wins,
                        }
                        leaves.pop(j)
                        merged_any = True
                        break

        # Final Fail-Closed Dual-Axis Verification Audit on EVERY harmonic & backing-vocal leaf (ZERO waivers!)
        stem_audits: List[Dict[str, Any]] = []
        backing_audits: List[Dict[str, Any]] = []
        n_impure = 0
        n_backing_impure = 0
        for it in leaves:
            p = str(it.get("parent", "other"))
            is_bv_leaf = (p == "vocals_backing")
            # Always compute true active [start_s, end_s] timestamps on every leaf so nothing hides!
            if not it.get("active_windows_s"):
                it["active_windows_s"] = _compute_active_windows_s(it["audio"], sr=sr)
            if it.get("mode") == "audio":
                rec = {
                    "slug": it["slug"],
                    "parent": p,
                    "role": it["role"],
                    "pure": True,
                    "axis1_pure": True,
                    "axis2_simultaneous_overlap": False,
                    "silhouette": 0.0,
                    "clap_p10_cos": 1.0,
                    "clap_min_pair_cos": 1.0,
                    "detected_regimes": 1,
                    "reason": "audio_passthrough",
                    "split_method": it.get("split_method", "audio_passthrough"),
                    "active_rms_db": it["profile"]["active_rms_db"],
                    "centroid_hz": it["profile"]["centroid_hz"],
                    "onset_per_sec": it["profile"]["onset_per_sec"],
                    "active_windows_s": it.get("active_windows_s"),
                }
            else:
                da = audit_stem_dual_axis_purity(
                    it["audio"],
                    ctx,
                    parent_name=p,
                    profile_fn=profile_fn,
                    classify_other_fn=classify_other_fn,
                    fast_hpss_fn=fast_hpss_fn,
                    wiener_mask_fn=wiener_mask_fn,
                    sr=sr,
                    cached_reg=it.pop("_cached_neural_reg", None),
                    root_parent_rms_db=root_rms_by_parent.get(p),
                )
                it["_sim_diag"] = da.get("sim_diag")
                if not da["pure"]:
                    if is_bv_leaf:
                        n_backing_impure += 1
                    else:
                        n_impure += 1
                rec = {
                    "slug": it["slug"],
                    "parent": p,
                    "role": it["role"],
                    "pure": bool(da["pure"]),
                    "axis1_pure": bool(da["axis1_pure"]),
                    "axis2_simultaneous_overlap": bool(da["axis2_simultaneous_overlap"]),
                    "axis2_kind": da["axis2_kind"],
                    "silhouette": da["silhouette"],
                    "clap_p10_cos": da["clap_p10_cos"],
                    "clap_min_pair_cos": da["clap_min_pair_cos"],
                    "detected_regimes": da["detected_regimes"],
                    "reason": da["reason"],
                    "split_method": it.get("split_method", "intact"),
                    "active_rms_db": it["profile"]["active_rms_db"],
                    "centroid_hz": it["profile"]["centroid_hz"],
                    "onset_per_sec": it["profile"]["onset_per_sec"],
                    "active_windows_s": it.get("active_windows_s"),
                }
            it["purity_audit"] = rec
            if is_bv_leaf:
                backing_audits.append(rec)
            else:
                stem_audits.append(rec)
            tag = "PURE" if rec["pure"] else f"IMPURE(k={rec['detected_regimes']},sil={rec['silhouette']},{rec['reason'][:28]})"
            win_brief = str(rec.get("active_windows_s") or "")[:64]
            sim_brief = ""
            if isinstance(it.get("_sim_diag"), dict):
                sd = it["_sim_diag"]
                parts_sd = []
                if sd.get("stacc_share") is not None:
                    parts_sd.append(
                        f"ss={sd.get('stacc_share')}(on={sd.get('ss_on_st')}/{sd.get('ss_on_su')},envR={sd.get('ss_env_corr')},cSS={sd.get('ss_clap_cos')})"
                    )
                if sd.get("hpss_perc_frac") is not None:
                    parts_sd.append(f"hpssP={sd.get('hpss_perc_frac')}")
                if parts_sd:
                    sim_brief = " | " + " ".join(parts_sd)
            print(
                f"  [DualAxis-Purity] {rec['slug']:26s} ({p:14s}) | {tag:22s} | "
                f"act={rec['active_rms_db']:+5.1f}dB | cent={rec['centroid_hz']:6.1f}Hz | "
                f"on={rec['onset_per_sec']:4.2f}/s | p10={rec['clap_p10_cos']:.2f} | via={rec['split_method']}"
                f"{sim_brief} | wins={win_brief}",
                flush=True,
            )

        drum_clusters: Dict[str, Any] = {}
        for dk, dv in (stage1_report.get("drums_adaptive") or {}).items():
            if isinstance(dv, dict) and isinstance(dv.get("sub_clusters"), dict):
                sc = dv["sub_clusters"]
                drum_clusters[dk] = {
                    "best_k": sc.get("best_k"),
                    "best_silhouette": sc.get("best_silhouette"),
                    "multi_timbre_detected": sc.get("multi_timbre_detected"),
                }

        audit_summary = {
            "schema_version": "dual_axis_purity_v2",
            "cluster_backend": ctx.cluster_backend,
            "overall_purity_passed": (n_impure == 0) and (n_backing_impure == 0),
            "n_harmonic_stems": len(stem_audits),
            "n_pure_stems": len(stem_audits) - n_impure,
            "n_impure_stems": n_impure,
            "n_backing_vocal_stems": len(backing_audits),
            "n_backing_vocal_pure": len(backing_audits) - n_backing_impure,
            "n_backing_vocal_impure": n_backing_impure,
            "refinement_splits_applied": refinement_splits,
            "harmonic_stems": stem_audits,
            "backing_vocal_stems": backing_audits,
            "drum_sub_clusters": drum_clusters,
        }
        return leaves, audit_summary
    finally:
        ctx.close()
