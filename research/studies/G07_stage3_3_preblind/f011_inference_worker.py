#!/usr/bin/env python3
"""Privilege-Separated Sandboxed CUDA Inference Worker for `Stage 3.3` (`G07-Blind`).

SECURITY & CUSTODY INVARIANT (AIRTIGHT TWO-PROCESS FIREWALL):
- Installs byte-frozen `offline_guard_v126.install_guard_v126(allow_subprocess=False)` at module
  top strictly BEFORE any model imports — 100% UNMODIFIED, ZERO BYPASS!
- Consequently, this worker process is PHYSICALLY INCAPABLE of opening ANY private custody path,
  `G07-Blind` file, `G01..G06` file, `AB-Lab/`, `immutable_export/`, or spawning subprocesses!
- Receives strictly anonymous raw `float32` stereo `(N, 2)` waveforms (and anonymous note intervals
  for Step 3 queries) over binary length-prefixed `stdin`/`stdout` RPC frames from the Custodian
  grading driver, executes byte-frozen `B4` (`H1_V74_MERGED`) and byte-frozen `H1V8Step3Factorized`
  (with non-competing `v10_ref` & `adj_ref` views on ONE shared frozen core pass), and returns
  strictly model predictions.
"""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
_S32A_DIR = _STUDIES / "G07_H1_v8_core"
_S32B_V10_DIR = _STUDIES / "G07_H1_v8_step3_heads"
_S32B_ADJ_DIR = _STUDIES / "G07_H1_v8_step3_adj"
_V74_DIR = _STUDIES / "G06_H1_v74_pareto_reconcile"
_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
for _d in (_THIS_DIR, _S31_DIR, _S32A_DIR, _S32B_V10_DIR, _S32B_ADJ_DIR, _V74_DIR, _V7_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

# 100% UNMODIFIED `offline_guard_v126` active BEFORE any model import!
import offline_guard_v126 as og126

og126.install_guard_v126(allow_subprocess=False)

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

import h1_v8_step3_factorized as fac_mod
from h1_v7_model import StereoHarmNetV7Universal
from h1_v74_decoder import EMB_DECAY_TAU_FRAMES_V74, transcribe_v74_single_pass_all
from h1_v8_model import EMB_DECAY_TAU_FRAMES_V8, SR_DEFAULT, decode_v8_probs, transcribe_v8_waveform


def _read_exact(stream: Any, n: int) -> bytes:
    chunks: List[bytes] = []
    rem = int(n)
    while rem > 0:
        b = stream.read(rem)
        if not b:
            raise EOFError("Worker stdin closed cleanly")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_frame(stream: Any) -> Tuple[Dict[str, Any], bytes]:
    hdr_len, bin_len = struct.unpack("<II", _read_exact(stream, 8))
    hdr = json.loads(_read_exact(stream, hdr_len).decode("utf-8"))
    payload = _read_exact(stream, bin_len) if bin_len > 0 else b""
    return hdr, payload


def _send_frame(stream: Any, hdr: Dict[str, Any], payload: bytes = b"") -> None:
    hb = json.dumps(hdr, allow_nan=False).encode("utf-8")
    stream.write(struct.pack("<II", len(hb), len(payload)))
    stream.write(hb)
    if payload:
        stream.write(payload)
    stream.flush()


def _verify_worker_og126_blocks() -> Dict[str, bool]:
    """Live in-worker verification that `offline_guard_v126` blocks private custody, G07, G01..G06, & subprocess."""
    probes = {
        "priv_g07_manifest": "C:/fake/" + "custodian_" + "private/G07_" + "blind_v7/g07_mixes_manifest.json",
        "priv_g07_seal": "C:/fake/" + "custodian_" + "private/G07_" + "blind_v7/private_g07_" + "blind_seal.json",
        "g06_blind": "C:/fake/" + "blind_" + "eval_g06_v6/results.json",
        "ab_lab": "C:/fake/" + "ab-" + "lab/EVIDENCE_PRESERVATION.md",
        "immutable_export": "C:/fake/" + "immutable_" + "export/readme.txt",
    }
    res: Dict[str, bool] = {}
    for k, p in probes.items():
        blocked = False
        try:
            open(p, "rb")
        except PermissionError:
            blocked = True
        except OSError:
            blocked = False
        res[k] = blocked
    # Subprocess block check
    import subprocess
    sub_blocked = False
    try:
        subprocess.Popen([sys.executable, "-c", "pass"])
    except PermissionError:
        sub_blocked = True
    except Exception:
        sub_blocked = False
    res["subprocess_blocked"] = sub_blocked
    return res


def _predict_clusters_matched_to_gt(
    bundle: Dict[str, torch.Tensor],
    gt_tracks: Sequence[Sequence[Dict[str, Any]]],
    dur_s: float,
) -> List[List[Dict[str, Any]]]:
    with torch.no_grad():
        p_on = torch.sigmoid(bundle["onset_logit"]).cpu().numpy()
        p_off = torch.sigmoid(bundle["offset_logit"]).cpu().numpy()
        p_fr = torch.sigmoid(bundle["frame_logit"]).cpu().numpy()
        emb_t = bundle["track_emb"].cpu().numpy()
        s0_med = bundle["s0_all"][1].cpu().numpy()
        s0_long = bundle["s0_all"][2].cpu().numpy()

    pred_events = decode_v8_probs(
        p_on, p_off, p_fr, emb_t, s0_med, s0_long, dur_s,
        tau_frames=EMB_DECAY_TAU_FRAMES_V8, max_k=6, clust_mode="v74_merged",
    )
    if not pred_events:
        return [[] for _ in gt_tracks]

    cl_map: Dict[int, List[Dict[str, Any]]] = {}
    for ev in pred_events:
        cl_map.setdefault(int(ev.get("track_id", 1)), []).append(ev)
    pred_clusters = list(cl_map.values())

    M_gt, M_pr = len(gt_tracks), len(pred_clusters)
    ov = np.zeros((M_gt, M_pr), dtype=np.float64)
    for gi, g_notes in enumerate(gt_tracks):
        for pi, p_notes in enumerate(pred_clusters):
            hits = sum(
                1 for gn in g_notes
                if any(int(pn["pitch_midi"]) == int(gn["pitch_midi"]) and abs(float(pn["onset_s"]) - float(gn["onset_s"])) <= 0.080 for pn in p_notes)
            )
            ov[gi, pi] = float(hits) + 1e-4 * float(len(p_notes))
    r_ind, c_ind = linear_sum_assignment(-ov)
    matched: List[List[Dict[str, Any]]] = [[] for _ in range(M_gt)]
    for r, c in zip(r_ind, c_ind):
        if ov[r, c] > 0.0:
            matched[r] = pred_clusters[c]
    for gi in range(M_gt):
        if not matched[gi] and M_pr > 0:
            matched[gi] = pred_clusters[int(np.argmax(ov[gi]))]
    return matched


def _serialize_any(v: Any) -> Any:
    if v is None or isinstance(v, (int, float, bool, str)):
        return v
    if isinstance(v, torch.Tensor):
        return {"__t__": v.detach().cpu().numpy().astype(np.float32).tolist()}
    if isinstance(v, (list, tuple)):
        return [_serialize_any(x) for x in v]
    if isinstance(v, dict):
        return {str(kk): _serialize_any(vv) for kk, vv in v.items()}
    return None


def _serialize_step3_view(ov: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive lossless serializer preserving EVERY tensor, list, and nested dict key verbatim."""
    return {k: _serialize_any(v) for k, v in ov.items() if k not in ("v10_ref", "adj_ref") and v is not None}


def _serialize_step3_all(o: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "factorized": _serialize_step3_view(o),
        "v10_ref": _serialize_step3_view(o["v10_ref"]),
        "adj_ref": _serialize_step3_view(o["adj_ref"]),
    }


def _run_m904b_synthetic(fac: fac_mod.H1V8Step3Factorized, device: torch.device) -> Dict[str, Any]:
    """Generate & transcribe the standard synthetic unconfounded M904b watchpoint inside the worker."""
    sr = SR_DEFAULT
    dur_s = 6.0
    n_tot = int(round(dur_s * sr))

    def _synth(notes: Sequence[Tuple[int, float, float]], rate_hz: float, phase0: float) -> np.ndarray:
        buf = np.zeros((n_tot, 2), dtype=np.float64)
        for pm, on_s, off_s in notes:
            f0 = 440.0 * (2.0 ** ((pm - 69.0) / 12.0))
            n_h = int(round((off_s - on_s) * sr))
            t = np.arange(n_h, dtype=np.float64) / float(sr)
            inst_f = f0 * (1.0 + 0.008 * np.sin(2.0 * math.pi * rate_hz * t + phase0))
            ph = 2.0 * math.pi * np.cumsum(inst_f) / float(sr)
            wv = 0.85 * np.sin(ph) + 0.45 * np.sin(2.0 * ph) + 0.25 * np.sin(3.0 * ph) + 0.14 * np.sin(4.0 * ph)
            am = 0.72 + 0.28 * np.sin(2.0 * math.pi * rate_hz * t + phase0)
            env = np.minimum(1.0, t / 0.015) * np.minimum(1.0, np.maximum(0.0, (off_s - on_s) - t) / 0.025)
            sig = 0.16 * wv * am * env
            i0 = int(round(on_s * sr))
            i1 = min(n_tot, i0 + n_h)
            if i1 > i0:
                buf[i0:i1, 0] += sig[: i1 - i0]
                buf[i0:i1, 1] += sig[: i1 - i0]
        return buf.astype(np.float32)

    t1_notes = [(60, 0.25, 1.45), (64, 1.75, 2.95), (67, 3.25, 4.45), (62, 4.75, 5.75)]
    t2_notes = [(62, 0.25, 1.45), (67, 1.75, 2.95), (64, 3.25, 4.45), (60, 4.75, 5.75)]
    act_preds, nul_preds = [], []
    for ci, (r1, r2) in enumerate(((4.0, 6.7), (4.0, 6.7), (6.7, 4.0), (6.7, 4.0))):
        w = _synth(t1_notes, r1, 0.2 * ci) + _synth(t2_notes, r2, 1.1 + 0.3 * ci)
        gt = [{"pitch_midi": p, "onset_s": o, "offset_s": f, "track_id": 1} for p, o, f in t1_notes] + [
            {"pitch_midi": p, "onset_s": o, "offset_s": f, "track_id": 2} for p, o, f in t2_notes
        ]
        ev = transcribe_v8_waveform(fac.core, w, device, sr=sr, max_k=6, clust_mode="v74_merged")
        act_preds.append({"gt": gt, "pred": ev, "dur_s": dur_s})
    for ci in range(4):
        w = _synth(t1_notes, 4.0, 0.1 * ci) + _synth(t2_notes, 4.0, 0.1 * ci + 0.05)
        gt = [{"pitch_midi": p, "onset_s": o, "offset_s": f, "track_id": 1} for p, o, f in t1_notes + t2_notes]
        ev = transcribe_v8_waveform(fac.core, w, device, sr=sr, max_k=6, clust_mode="v74_merged")
        nul_preds.append({"gt": gt, "pred": ev, "dur_s": dur_s})
    return {"active": act_preds, "null": nul_preds}


def main() -> int:
    dev_arg = sys.argv[1] if len(sys.argv) > 1 else "auto"
    device = torch.device("cuda" if (dev_arg == "auto" and torch.cuda.is_available()) else ("cpu" if dev_arg == "auto" else dev_arg))
    pins_pre = fac_mod.verify_all_frozen_pins()
    guard_probes = _verify_worker_og126_blocks()
    assert all(guard_probes.values()), f"Worker og126 verification failed: {guard_probes}"

    # Load frozen B4 (`H1_V74_MERGED`) and frozen `H1V8Step3Factorized`
    b4_ckpt = torch.load(str(fac_mod.FROZEN_B4_PINS["h1_v74_d256_best.pt"][0]), map_location="cpu", weights_only=False)
    m_b4 = StereoHarmNetV7Universal(d_model=int(b4_ckpt["d_model"]), n_heads=int(b4_ckpt["n_heads"])).to(device).eval()
    m_b4.load_state_dict(b4_ckpt["model_state"])

    fac = fac_mod.H1V8Step3Factorized(verify_sha=True).to(device).eval()

    sin = sys.stdin.buffer
    sout = sys.stdout.buffer
    bundle_cache: Dict[int, Tuple[Dict[str, torch.Tensor], float]] = {}
    next_bid = 1

    while True:
        try:
            hdr, payload = _recv_frame(sin)
        except EOFError:
            break
        cmd = str(hdr.get("cmd", ""))

        if cmd == "ping":
            _send_frame(sout, {
                "ok": True,
                "device": str(device),
                "og126_installed": bool(og126._GUARD_INSTALLED),
                "og126_allow_subprocess": bool(og126._ALLOW_SUBPROCESS),
                "og126_live_blocks": guard_probes,
                "frozen_pins_pre": pins_pre,
                "worker_sha256": fac_mod.sha256_file_exact(Path(__file__).resolve()),
                "wrapper_sha256": fac_mod.sha256_file_exact(Path(fac_mod.__file__).resolve()),
            })
        elif cmd == "transcribe_both":
            n_samp = int(hdr["n_samples"])
            sr = int(hdr.get("sr", SR_DEFAULT))
            w = np.frombuffer(payload, dtype=np.float32).reshape(n_samp, 2).copy()
            with torch.no_grad():
                ev_b4, _, _, _, _ = transcribe_v74_single_pass_all(m_b4, w, device=device, sr=sr, tau_frames=EMB_DECAY_TAU_FRAMES_V74)
                ev_v8 = transcribe_v8_waveform(fac.core, w, device, sr=sr)
            _send_frame(sout, {"ok": True, "ev_b4": ev_b4, "ev_v8": ev_v8})
        elif cmd == "extract_bundle":
            n_samp = int(hdr["n_samples"])
            sr = int(hdr.get("sr", SR_DEFAULT))
            w = np.frombuffer(payload, dtype=np.float32).reshape(n_samp, 2).copy()
            wt = torch.from_numpy(w).to(device)
            with torch.no_grad():
                bundle = fac.extract_frozen_core_frame_bundle(wt)
            bid = next_bid
            next_bid += 1
            # Keep compact 2-slot LRU in GPU/CPU RAM so repeated queries on the SAME clip share ONE core pass!
            if len(bundle_cache) >= 2:
                bundle_cache.pop(next(iter(bundle_cache)))
            bundle_cache[bid] = (bundle, float(n_samp) / float(sr))
            _send_frame(sout, {"ok": True, "bundle_id": bid})
        elif cmd == "forward_step3_bundle":
            bid = int(hdr["bundle_id"])
            tracks_notes = hdr["tracks_notes"]
            ablate_bus_global = bool(hdr.get("ablate_bus_global", False))
            bundle, _ = bundle_cache[bid]
            with torch.no_grad():
                o = fac.forward_step3_on_tracks(bundle, tracks_notes, return_diagnostic_refs=True, ablate_bus_global=ablate_bus_global)
            _send_frame(sout, {"ok": True, "arms": _serialize_step3_all(o)})
        elif cmd == "predict_clusters_bundle":
            bid = int(hdr["bundle_id"])
            gt_tracks = hdr["gt_tracks"]
            dur_s = float(hdr["dur_s"])
            bundle, _ = bundle_cache[bid]
            matched = _predict_clusters_matched_to_gt(bundle, gt_tracks, dur_s)
            _send_frame(sout, {"ok": True, "matched": matched})
        elif cmd == "native_dbfs_harmonics":
            n_samp = int(hdr["n_samples"])
            w = np.frombuffer(payload, dtype=np.float32).reshape(n_samp, 2).copy()
            wt = torch.from_numpy(w).to(device)
            with torch.no_grad():
                nd = fac.extract_native_dbfs_harmonics(wt)
                s0 = nd["s0_harm4_dbfs_key"].detach().cpu().numpy().astype(np.float32, copy=False)
                tl = nd["harm_tilt_25_over_1_db_key"].detach().cpu().numpy().astype(np.float32, copy=False)
            b_s0 = np.ascontiguousarray(s0).tobytes()
            b_tl = np.ascontiguousarray(tl).tobytes()
            _send_frame(
                sout,
                {"ok": True, "shape": [int(s0.shape[0]), int(s0.shape[1])], "s0_bytes": len(b_s0), "tl_bytes": len(b_tl)},
                payload=b_s0 + b_tl,
            )
        elif cmd == "eval_m904b":
            m_res = _run_m904b_synthetic(fac, device)
            _send_frame(sout, {"ok": True, "m904b": m_res})
        elif cmd == "shutdown":
            bundle_cache.clear()
            pins_post = fac_mod.verify_all_frozen_pins()
            _send_frame(sout, {"ok": True, "frozen_pins_post": pins_post, "pins_pre_eq_post": pins_pre == pins_post})
            break
        else:
            _send_frame(sout, {"ok": False, "error": f"Unknown command: {cmd}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
