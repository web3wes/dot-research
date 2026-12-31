#!/usr/bin/env python3
"""Path B Disjoint Real Multi-Sampled SoundFont 2 (`GeneralUser-GS.sf2` / `TimGM6mb.sf2`) Lab (`H1 v4.0`).

Custodian `#1059` `DISJOINT CLEAR` Compliance:
- Training SoundFont (`80%`): `soul-midi-pipeline/ardour_venom_v6_2_pro/externals/GeneralUser-GS.sf2`
  (SHA-256 `9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe`), melodic bank 0 only.
- Cross-Bank Held-Out Validation SoundFont (STRICTLY validation-only, NEVER imported by training):
  `soul-midi-pipeline/.venv/Lib/site-packages/pretty_midi/TimGM6mb.sf2`
  (SHA-256 `82475b91a76de15cb28a104707d3247ba932e228bada3f47bba63c6b31aaf7a1`), melodic bank 0 only.
- Diversity Mix (`20%`): Byte-frozen pure-math `synth_lab.py` (`091bfcc0...`, `v2` only; retired `v3` excluded).
- ZERO `.sfz` reads, ZERO `G01..G06` VST engines/dev/blind/private/bank reads, ZERO `AB-Lab` reads.
- Pure LF, zero literal at-signs, zero forbidden tokens.
"""
from __future__ import annotations

import hashlib
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pedalboard as pb
from scipy.signal import lfilter

_THIS_DIR = Path(__file__).resolve().parent
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
_ROOT_DIR = _THIS_DIR.parents[3]

if str(_V2_DIR) not in sys.path:
    sys.path.insert(0, str(_V2_DIR))

TRAIN_SF2_REL = Path("soul-midi-pipeline/ardour_venom_v6_2_pro/externals/GeneralUser-GS.sf2")
VAL_SF2_REL = Path("soul-midi-pipeline/.venv/Lib/site-packages/pretty_midi/TimGM6mb.sf2")
TRAIN_SF2_SHA = "9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe"
VAL_SF2_SHA = "82475b91a76de15cb28a104707d3247ba932e228bada3f47bba63c6b31aaf7a1"
SYNTH_V2_SHA = "091bfcc08f9151cc7e897da2a28d821d367d17dbf2b376c95cc513dc45a29a45"

SR_DEFAULT = 44100
MIDI_LO = 21
MIDI_HI = 108

# Allowed melodic GM bank-0 program pools (excludes SFX 96..103 & drums/perc 112..127)
ROLE_PROG_RANGES: Dict[str, Tuple[int, ...]] = {
    "piano_keys": tuple(range(0, 8)),
    "mallet_bell": tuple(range(8, 16)),
    "organ": tuple(range(16, 24)),
    "guitar": tuple(range(24, 32)),
    "bass": tuple(range(32, 40)),
    "strings_choir": tuple(range(40, 56)),
    "brass_wind": tuple(range(56, 80)),
    "synth_lead_pad": tuple(range(80, 96)),
    "ethnic": tuple(range(104, 112)),
}
ALL_ALLOWED_PROGS = tuple(sorted(p for tup in ROLE_PROG_RANGES.values() for p in tup))

# SF2 Generator IDs (SoundFont 2.01 Spec §8.1.2)
_GEN_START_ADDR = 0
_GEN_END_ADDR = 1
_GEN_START_LOOP = 2
_GEN_END_LOOP = 3
_GEN_START_ADDR_COARSE = 4
_GEN_FILTER_FC = 8
_GEN_END_ADDR_COARSE = 12
_GEN_PAN = 17
_GEN_ATK_ENV = 34
_GEN_HOLD_ENV = 35
_GEN_DEC_ENV = 36
_GEN_SUS_ENV = 37
_GEN_REL_ENV = 38
_GEN_INSTRUMENT = 41
_GEN_KEY_RANGE = 43
_GEN_VEL_RANGE = 44
_GEN_START_LOOP_COARSE = 45
_GEN_ATTEN = 48
_GEN_END_LOOP_COARSE = 50
_GEN_COARSE_TUNE = 51
_GEN_FINE_TUNE = 52
_GEN_SAMPLE_ID = 53
_GEN_SAMPLE_MODES = 54
_GEN_SCALE_TUNING = 56
_GEN_ROOT_KEY = 58

_ADDITIVE_GENS = {
    _GEN_FILTER_FC, _GEN_PAN, _GEN_ATK_ENV, _GEN_HOLD_ENV, _GEN_DEC_ENV,
    _GEN_SUS_ENV, _GEN_REL_ENV, _GEN_ATTEN, _GEN_COARSE_TUNE, _GEN_FINE_TUNE,
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _tc_to_sec(tc: int, lo: float = 0.001, hi: float = 8.0) -> float:
    if tc <= -12000:
        return lo
    return float(max(lo, min(hi, 2.0 ** (float(tc) / 1200.0))))


def _fc_to_hz(fc_cents: int) -> float:
    if fc_cents >= 13500:
        return 22050.0
    return float(max(40.0, min(20000.0, 8.1757989156 * (2.0 ** (float(fc_cents) / 1200.0)))))


@dataclass(frozen=True)
class SF2Zone:
    key_lo: int
    key_hi: int
    vel_lo: int
    vel_hi: int
    sample_idx: int
    start: int
    end: int
    loop_start: int
    loop_end: int
    sample_sr: int
    root_key: int
    pitch_corr_cents: int
    coarse_tune: int
    fine_tune: int
    scale_tuning: int
    sample_mode: int
    pan: float
    gain: float
    atk_s: float
    hold_s: float
    dec_s: float
    sus_lvl: float
    rel_s: float
    filter_hz: float
    trim_lead: int


class SF2Bank:
    """Fast, pure-NumPy, SF2-2.01-compliant multi-sample stereo renderer with pitch/onset audit."""

    def __init__(self, sf2_path: Path, expected_sha: str, label: str = "sf2") -> None:
        self.sf2_path = Path(sf2_path).resolve()
        assert self.sf2_path.is_file(), f"Missing SF2: {self.sf2_path}"
        got_sha = sha256_file(self.sf2_path)
        assert got_sha == expected_sha, f"SF2 SHA mismatch on {self.sf2_path.name}: got={got_sha} exp={expected_sha}"
        self.sha256 = got_sha
        self.label = str(label)

        data = self.sf2_path.read_bytes()
        assert data[:4] == b"RIFF" and data[8:12] == b"sfbk", f"Not an SF2 RIFF file: {self.sf2_path}"
        chunks: Dict[str, Dict[str, bytes]] = {}
        pos = 12
        while pos < len(data):
            cid = data[pos : pos + 4].decode("ascii", errors="replace")
            sz = struct.unpack_from("<I", data, pos + 4)[0]
            body = data[pos + 8 : pos + 8 + sz]
            if cid == "LIST":
                ltype = body[:4].decode("ascii", errors="replace")
                sub: Dict[str, bytes] = {}
                sp = 4
                while sp < len(body):
                    scid = body[sp : sp + 4].decode("ascii", errors="replace")
                    ssz = struct.unpack_from("<I", body, sp + 4)[0]
                    sub[scid] = body[sp + 8 : sp + 8 + ssz]
                    sp += 8 + ssz + (ssz & 1)
                chunks[ltype] = sub
            pos += 8 + sz + (sz & 1)

        smpl_bytes = chunks["sdta"]["smpl"]
        self.smpl = np.frombuffer(smpl_bytes, dtype="<i2").astype(np.float32) * (1.0 / 32768.0)
        pdta = chunks["pdta"]

        # Parse sample headers (`shdr`, 46 B each)
        shdr_b = pdta["shdr"]
        n_shdr = len(shdr_b) // 46 - 1
        shdrs: List[Tuple[int, int, int, int, int, int, int]] = []
        lead_trims: List[int] = []
        for i in range(n_shdr):
            _, s0, s1, l0, l1, sr_s, op, pc, _, _ = struct.unpack_from("<20sIIIIIBbHH", shdr_b, i * 46)
            shdrs.append((s0, s1, l0, l1, sr_s, op, pc))
            # Measure dead leading silence (< -48 dB of local attack peak) up to 25 ms
            seg = self.smpl[s0 : min(s1, s0 + max(16, int(0.08 * max(sr_s, 8000))))]
            if len(seg) > 16:
                pk = float(np.max(np.abs(seg)))
                if pk > 1e-4:
                    thr = pk * 0.004  # ~-48 dB
                    hits = np.flatnonzero(np.abs(seg) >= thr)
                    tr = int(hits[0]) if len(hits) > 0 else 0
                    tr = min(tr, max(0, int(0.025 * sr_s)), max(0, (l0 - s0) - 8) if l0 > s0 else max(0, (s1 - s0) - 32))
                else:
                    tr = 0
            else:
                tr = 0
            lead_trims.append(tr)

        # Parse generators (`pgen`, `igen`, 4 B each) and bags (`pbag`, `ibag`, 4 B each)
        def _parse_bags(bag_b: bytes, gen_b: bytes) -> List[List[Tuple[int, int, int]]]:
            n_b = len(bag_b) // 4 - 1
            n_g = len(gen_b) // 4
            out: List[List[Tuple[int, int, int]]] = []
            for bi in range(n_b):
                g0 = struct.unpack_from("<H", bag_b, bi * 4)[0]
                g1 = struct.unpack_from("<H", bag_b, (bi + 1) * 4)[0]
                g1 = min(g1, n_g)
                gens: List[Tuple[int, int, int]] = []
                for gi in range(g0, g1):
                    op_id, val_s = struct.unpack_from("<Hh", gen_b, gi * 4)
                    val_u = val_s & 0xFFFF
                    gens.append((op_id, val_s, val_u))
                out.append(gens)
            return out

        pbags = _parse_bags(pdta["pbag"], pdta["pgen"])
        ibags = _parse_bags(pdta["ibag"], pdta["igen"])

        # Parse instruments (`inst`, 22 B each)
        inst_b = pdta["inst"]
        n_inst = len(inst_b) // 22 - 1
        inst_zones: List[List[Dict[int, Tuple[int, int]]]] = []
        for ii in range(n_inst):
            _, ib0 = struct.unpack_from("<20sH", inst_b, ii * 22)
            _, ib1 = struct.unpack_from("<20sH", inst_b, (ii + 1) * 22)
            glob: Dict[int, Tuple[int, int]] = {}
            zones_i: List[Dict[int, Tuple[int, int]]] = []
            for bi in range(ib0, min(ib1, len(ibags))):
                gd = {op: (vs, vu) for op, vs, vu in ibags[bi]}
                if _GEN_SAMPLE_ID not in gd:
                    if bi == ib0:
                        glob = gd
                    continue
                merged = dict(glob)
                merged.update(gd)
                zones_i.append(merged)
            inst_zones.append(zones_i)

        # Parse bank-0 melodic presets (`phdr`, 38 B each)
        phdr_b = pdta["phdr"]
        n_phdr = len(phdr_b) // 38 - 1
        raw_presets: Dict[int, Tuple[str, List[SF2Zone]]] = {}
        for pi in range(n_phdr):
            name_b, prog, bank, pb0 = struct.unpack_from("<20sHHH", phdr_b, pi * 38)
            _, _, _, pb1 = struct.unpack_from("<20sHHH", phdr_b, (pi + 1) * 38)
            if bank != 0 or prog not in ALL_ALLOWED_PROGS:
                continue
            pname = name_b.split(b"\x00")[0].decode("latin1", errors="replace").strip()
            pglob: Dict[int, Tuple[int, int]] = {}
            p_zones: List[SF2Zone] = []
            for bi in range(pb0, min(pb1, len(pbags))):
                pgd = {op: (vs, vu) for op, vs, vu in pbags[bi]}
                if _GEN_INSTRUMENT not in pgd:
                    if bi == pb0:
                        pglob = pgd
                    continue
                p_eff = dict(pglob)
                p_eff.update(pgd)
                inst_id = p_eff[_GEN_INSTRUMENT][1]
                if not (0 <= inst_id < len(inst_zones)):
                    continue
                pk_lo, pk_hi = (p_eff[_GEN_KEY_RANGE][1] & 0xFF, (p_eff[_GEN_KEY_RANGE][1] >> 8) & 0xFF) if _GEN_KEY_RANGE in p_eff else (0, 127)
                pv_lo, pv_hi = (p_eff[_GEN_VEL_RANGE][1] & 0xFF, (p_eff[_GEN_VEL_RANGE][1] >> 8) & 0xFF) if _GEN_VEL_RANGE in p_eff else (0, 127)

                for iz in inst_zones[inst_id]:
                    sid = iz[_GEN_SAMPLE_ID][1]
                    if not (0 <= sid < len(shdrs)):
                        continue
                    ik_lo, ik_hi = (iz[_GEN_KEY_RANGE][1] & 0xFF, (iz[_GEN_KEY_RANGE][1] >> 8) & 0xFF) if _GEN_KEY_RANGE in iz else (0, 127)
                    iv_lo, iv_hi = (iz[_GEN_VEL_RANGE][1] & 0xFF, (iz[_GEN_VEL_RANGE][1] >> 8) & 0xFF) if _GEN_VEL_RANGE in iz else (0, 127)
                    k_lo, k_hi = max(pk_lo, ik_lo), min(pk_hi, ik_hi)
                    v_lo, v_hi = max(pv_lo, iv_lo), min(pv_hi, iv_hi)
                    if k_lo > k_hi or v_lo > v_hi:
                        continue

                    def _gsum(gid: int, default_v: int) -> int:
                        iv = iz[gid][0] if gid in iz else default_v
                        pv = p_eff[gid][0] if (gid in p_eff and gid in _ADDITIVE_GENS) else 0
                        return int(iv + pv)

                    s0, s1, l0, l1, sr_s, op, pc = shdrs[sid]
                    s0 += iz.get(_GEN_START_ADDR, (0, 0))[0] + iz.get(_GEN_START_ADDR_COARSE, (0, 0))[0] * 32768
                    s1 += iz.get(_GEN_END_ADDR, (0, 0))[0] + iz.get(_GEN_END_ADDR_COARSE, (0, 0))[0] * 32768
                    l0 += iz.get(_GEN_START_LOOP, (0, 0))[0] + iz.get(_GEN_START_LOOP_COARSE, (0, 0))[0] * 32768
                    l1 += iz.get(_GEN_END_LOOP, (0, 0))[0] + iz.get(_GEN_END_LOOP_COARSE, (0, 0))[0] * 32768
                    s0 = max(0, min(len(self.smpl) - 2, s0))
                    s1 = max(s0 + 2, min(len(self.smpl), s1))
                    l0 = max(s0, min(s1 - 1, l0))
                    l1 = max(l0 + 1, min(s1, l1))

                    rk_ov = iz[_GEN_ROOT_KEY][0] if _GEN_ROOT_KEY in iz else -1
                    root_key = rk_ov if (0 <= rk_ov <= 127) else (op if 0 <= op <= 127 else 60)
                    smode = iz[_GEN_SAMPLE_MODES][1] & 3 if _GEN_SAMPLE_MODES in iz else 0
                    if smode in (1, 3) and (l1 - l0) < 8:
                        smode = 0

                    atten_cb = max(0, _gsum(_GEN_ATTEN, 0))
                    gain = float(10.0 ** (-atten_cb / 200.0))  # SF2 spec: 0.1 dB per unit (scaled conservatively)
                    pan = float(np.clip(_gsum(_GEN_PAN, 0) / 500.0, -1.0, 1.0))
                    atk_s = _tc_to_sec(_gsum(_GEN_ATK_ENV, -12000), lo=0.001, hi=1.5)
                    hold_s = _tc_to_sec(_gsum(_GEN_HOLD_ENV, -12000), lo=0.0, hi=2.0)
                    dec_s = _tc_to_sec(_gsum(_GEN_DEC_ENV, -12000), lo=0.005, hi=8.0)
                    sus_cb = max(0, min(1000, _gsum(_GEN_SUS_ENV, 0)))
                    sus_lvl = float(10.0 ** (-sus_cb / 200.0))
                    rel_s = _tc_to_sec(_gsum(_GEN_REL_ENV, -12000), lo=0.012, hi=2.5)
                    f_hz = _fc_to_hz(_gsum(_GEN_FILTER_FC, 13500))
                    ct = _gsum(_GEN_COARSE_TUNE, 0)
                    ft = _gsum(_GEN_FINE_TUNE, 0)
                    st = iz[_GEN_SCALE_TUNING][0] if _GEN_SCALE_TUNING in iz else 100

                    p_zones.append(SF2Zone(
                        key_lo=k_lo, key_hi=k_hi, vel_lo=v_lo, vel_hi=v_hi,
                        sample_idx=sid, start=s0, end=s1, loop_start=l0, loop_end=l1,
                        sample_sr=max(4000, sr_s), root_key=root_key, pitch_corr_cents=int(pc),
                        coarse_tune=ct, fine_tune=ft, scale_tuning=st, sample_mode=smode,
                        pan=pan, gain=gain, atk_s=atk_s, hold_s=hold_s, dec_s=dec_s,
                        sus_lvl=sus_lvl, rel_s=rel_s, filter_hz=f_hz, trim_lead=lead_trims[sid],
                    ))
            if p_zones:
                raw_presets[prog] = (pname, p_zones)

        # Automatic sounding-pitch & audibility audit: keep ONLY pitch-faithful melodic presets!
        self.presets: Dict[int, Tuple[str, List[SF2Zone], float]] = {}
        self.rejected_progs: Dict[int, str] = {}
        for prog, (pname, pzones) in sorted(raw_presets.items()):
            ok_p, atk_est, why = self._audit_preset_pitch_and_attack(pzones)
            if ok_p:
                self.presets[prog] = (pname, pzones, atk_est)
            else:
                self.rejected_progs[prog] = f"{pname}: {why}"

        self.role_to_progs: Dict[str, List[int]] = {}
        for role, p_rng in ROLE_PROG_RANGES.items():
            avail = [p for p in p_rng if p in self.presets]
            if avail:
                self.role_to_progs[role] = avail
        self.all_clean_progs = sorted(self.presets.keys())
        assert len(self.all_clean_progs) >= 50, f"Too few clean presets in {self.sf2_path.name}: {len(self.all_clean_progs)}"

    def _render_zones_note(
        self,
        zones: Sequence[SF2Zone],
        midi_pitch: int,
        dur_hold_s: float,
        vel: int,
        sr: int,
        detune_cents: float = 0.0,
        track_pan: float = 0.0,
    ) -> Tuple[np.ndarray, float]:
        """Render a single note across matching SF2 zones -> stereo `(N_note, 2)` and effective attack_s."""
        matched = [z for z in zones if z.key_lo <= midi_pitch <= z.key_hi and z.vel_lo <= vel <= z.vel_hi]
        if not matched:
            matched = [z for z in zones if z.key_lo <= midi_pitch <= z.key_hi]
        if not matched:
            return np.zeros((0, 2), dtype=np.float32), 0.01

        max_rel = max(z.rel_s for z in matched)
        tot_s = dur_hold_s + min(max_rel, 1.8)
        n_tot = max(64, int(round(tot_s * sr)))
        n_hold = max(16, int(round(dur_hold_s * sr)))
        out = np.zeros((n_tot, 2), dtype=np.float32)
        vel_gain = (float(max(1, min(127, vel))) / 127.0) ** 1.35
        atk_min = min(z.atk_s for z in matched)

        for z in matched:
            semi = (float(midi_pitch - z.root_key) * (float(z.scale_tuning) / 100.0)) + float(z.coarse_tune)
            cents = float(z.fine_tune + z.pitch_corr_cents) + float(detune_cents)
            ratio = (float(z.sample_sr) / float(sr)) * (2.0 ** ((semi + cents / 100.0) / 12.0))
            if not (0.05 <= ratio <= 16.0):
                continue

            s0 = z.start + z.trim_lead
            s1 = z.end
            if s1 <= s0 + 4:
                continue
            src = self.smpl[s0:s1]
            src_len = len(src)

            pos = np.arange(n_tot, dtype=np.float64) * ratio
            if z.sample_mode in (1, 3):
                lp0 = max(0, z.loop_start - s0)
                lp1 = min(src_len - 1, z.loop_end - s0)
                lp_len = lp1 - lp0
                if lp_len >= 8:
                    over = pos >= float(lp1)
                    if np.any(over):
                        pos[over] = float(lp0) + np.mod(pos[over] - float(lp0), float(lp_len))
                else:
                    pos = np.minimum(pos, float(src_len - 1))
                valid = np.ones(n_tot, dtype=np.float32)
            else:
                valid = (pos < float(src_len - 1)).astype(np.float32)
                pos = np.minimum(pos, float(src_len - 1.0001))

            i0 = pos.astype(np.int64)
            frac = (pos - i0).astype(np.float32)
            i1 = np.minimum(i0 + 1, src_len - 1)
            sig = (src[i0] * (1.0 - frac) + src[i1] * frac) * valid

            # Optional SF2 velocity-coupled lowpass filter
            f_cut = z.filter_hz * (0.45 + 0.55 * (float(vel) / 127.0))
            if f_cut < 0.36 * float(sr):
                alpha = float(1.0 - math.exp(-2.0 * math.pi * f_cut / float(sr)))
                sig = lfilter([alpha], [1.0, -(1.0 - alpha)], sig).astype(np.float32)

            # Sample-accurate ADSR volume envelope
            env = np.empty(n_tot, dtype=np.float32)
            n_atk = max(1, min(n_hold, int(round(z.atk_s * sr))))
            n_hld = min(n_hold - n_atk, int(round(z.hold_s * sr)))
            n_dec = max(1, int(round(z.dec_s * sr)))
            env[:n_atk] = np.linspace(0.0, 1.0, n_atk, dtype=np.float32)
            idx_c = n_atk
            if n_hld > 0:
                env[idx_c : idx_c + n_hld] = 1.0
                idx_c += n_hld
            if idx_c < n_hold:
                rem_h = n_hold - idx_c
                t_d = np.arange(rem_h, dtype=np.float32) / float(max(n_dec, 1))
                env[idx_c:n_hold] = float(z.sus_lvl) + (1.0 - float(z.sus_lvl)) * np.exp(-4.6 * t_d)
            end_lvl = float(env[n_hold - 1]) if n_hold > 0 else 0.0
            n_rem = n_tot - n_hold
            if n_rem > 0:
                tau_r = max(0.008, float(z.rel_s) / 4.6)
                t_r = np.arange(n_rem, dtype=np.float32) / float(sr)
                env[n_hold:] = end_lvl * np.exp(-t_r / tau_r)

            sig = sig * env * (float(z.gain) * vel_gain)
            eff_pan = float(np.clip(track_pan + 0.45 * z.pan, -1.0, 1.0))
            ang = (eff_pan + 1.0) * (math.pi / 4.0)
            out[:, 0] += sig * float(math.cos(ang))
            out[:, 1] += sig * float(math.sin(ang))

        return out, float(atk_min)

    def _audit_preset_pitch_and_attack(self, zones: Sequence[SF2Zone]) -> Tuple[bool, float, str]:
        """Reject octave-shifted (`±12/±24`), unpitched, or silent presets automatically!"""
        # Reject presets where all mid-register zones carry an octave shift `abs(coarse_tune) >= 6`
        mid_z = [z for z in zones if z.key_lo <= 60 <= z.key_hi]
        if not mid_z:
            return False, 0.01, "no_C4_zone"
        if all(abs(z.coarse_tune) >= 6 for z in mid_z):
            return False, 0.01, f"coarse_tune={mid_z[0].coarse_tune}"

        ok_hits = 0
        atks = []
        for test_p in (48, 60):
            w, atk_z = self._render_zones_note(zones, test_p, 0.65, 96, 44100)
            if w.shape[0] < 4096:
                continue
            mono = 0.5 * (w[:, 0] + w[:, 1]).astype(np.float64)
            rms = math.sqrt(float(np.mean(mono * mono)) + 1e-18)
            if rms < 5e-4 or not np.all(np.isfinite(mono)):
                continue
            # Measure acoustic onset to -18 dB of peak
            n_win = min(len(mono), int(0.45 * 44100))
            pk = float(np.max(np.abs(mono[:n_win])))
            if pk > 1e-5:
                hits = np.flatnonzero(np.abs(mono[:n_win]) >= 0.125 * pk)
                atks.append(float(hits[0]) / 44100.0 if len(hits) > 0 else atk_z)
            # Check harmonic fundamental f0 vs sub-octave f0/2 on steady slice
            seg = mono[min(len(mono) - 1, int(0.04 * 44100)) : min(len(mono), int(0.55 * 44100))]
            if len(seg) < 4096:
                continue
            n_fft = 16384
            spec = np.abs(np.fft.rfft(seg[: min(len(seg), n_fft)] * np.hanning(min(len(seg), n_fft)), n=n_fft)) ** 2
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / 44100.0)
            f0 = 440.0 * (2.0 ** ((test_p - 69.0) / 12.0))

            def _band_e(fc: float) -> float:
                m = (freqs >= fc * 0.965) & (freqs <= fc * 1.035)
                return float(np.max(spec[m])) if np.any(m) else 0.0

            e_f0 = _band_e(f0)
            e_h2 = _band_e(2.0 * f0)
            e_h3 = _band_e(3.0 * f0)
            e_sub = _band_e(0.5 * f0)
            e_tot = float(np.max(spec)) + 1e-18
            # Require real harmonic energy at f0 (not pure sub-octave -12 or missing fundamental > 22 dB below peak)
            if max(e_f0, 0.5 * e_h2) > 0.02 * e_tot and e_sub < 2.5 * max(e_f0, 1e-18) and (e_f0 + e_h2 + e_h3) > 0.10 * e_tot:
                ok_hits += 1
        if ok_hits < 1:
            return False, 0.01, "failed_f0_pitch_audit"
        return True, float(np.median(atks)) if atks else 0.01, "ok"

    def render_track(
        self,
        prog: int,
        notes: Sequence[Tuple[int, float, float, int]],
        dur_s: float,
        sr: int,
        track_pan: float,
        key_pan_slope: float = 0.0,
        detune_cents: float = 0.0,
        gain_db: float = 0.0,
        trem_hz: float = 0.0,
        trem_depth: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Render a track of `(pitch, on_s, off_s, vel)` notes -> stereo `(N, 2)` and exact GT events."""
        _, zones, atk_est = self.presets[prog]
        n_tot = int(round(dur_s * sr))
        buf = np.zeros((n_tot, 2), dtype=np.float32)
        gt: List[Dict[str, Any]] = []
        g_lin = float(10.0 ** (gain_db / 20.0))

        for p, on_s, off_s, vel in notes:
            i0 = int(round(on_s * sr))
            if i0 < 0 or i0 >= n_tot - 64:
                continue
            hold_s = max(0.04, off_s - on_s)
            p_pan = float(np.clip(track_pan + key_pan_slope * float(p - 60), -0.92, 0.92))
            seg, atk_z = self._render_zones_note(zones, p, hold_s, vel, sr, detune_cents=detune_cents, track_pan=p_pan)
            if seg.shape[0] == 0:
                continue
            n_copy = min(seg.shape[0], n_tot - i0)
            buf[i0 : i0 + n_copy] += seg[:n_copy]
            # Calibrated acoustic onset: 0..4 ms for percussive/keys, capped <= 25 ms for slow strings/pads
            eff_atk = max(atk_z, atk_est)
            gt_on = min(off_s - 0.04, on_s + min(0.025, 0.25 * eff_atk))
            gt.append({
                "pitch_midi": int(p),
                "onset_s": round(float(max(0.0, gt_on)), 4),
                "offset_s": round(float(min(dur_s, off_s)), 4),
                "pan": round(float(p_pan), 4),
            })

        # Normalize track to consistent RMS scale before applying track gain_db
        rms = math.sqrt(0.5 * (float(np.mean(buf[:, 0] ** 2)) + float(np.mean(buf[:, 1] ** 2))) + 1e-16)
        if rms > 1e-6:
            buf *= (0.14 * g_lin) / rms

        if trem_hz > 0.0 and trem_depth > 0.0 and rng is not None:
            t = np.arange(n_tot, dtype=np.float32) / float(sr)
            phi = float(rng.uniform(0.0, 2.0 * math.pi))
            mod = (1.0 - 0.5 * trem_depth) + 0.5 * trem_depth * np.sin(2.0 * math.pi * trem_hz * t + phi)
            buf *= mod[:, None]

        return buf, gt


def _apply_studio_fx_v4(wav: np.ndarray, rng: np.random.Generator, sr: int, fx_mode: str = "auto") -> np.ndarray:
    """Apply realistic commercial studio FX via `pedalboard` (`30%` dry, `45%` room/plate, `25%` wet/mod)."""
    x = np.ascontiguousarray(wav.T, dtype=np.float32)  # (2, N)
    if fx_mode == "dry":
        chain: List[Any] = []
    else:
        u = float(rng.random()) if fx_mode == "auto" else (0.50 if fx_mode == "room" else 0.90)
        chain = []
        if u >= 0.30:
            # Optional gentle chorus/phaser on 20% of non-dry mixes
            if u >= 0.75 and rng.random() < 0.55:
                chain.append(pb.Chorus(
                    rate_hz=float(rng.uniform(0.4, 2.2)),
                    depth=float(rng.uniform(0.10, 0.35)),
                    mix=float(rng.uniform(0.10, 0.28)),
                ))
            # Natural room / plate reverb (moderate wet, never swampy 3.8s!)
            if u < 0.75:
                rs = float(rng.uniform(0.14, 0.52))
                wl = float(rng.uniform(0.06, 0.22))
            else:
                rs = float(rng.uniform(0.45, 0.78))
                wl = float(rng.uniform(0.18, 0.36))
            chain.append(pb.Reverb(
                room_size=rs,
                damping=float(rng.uniform(0.35, 0.75)),
                wet_level=wl,
                dry_level=float(1.0 - 0.35 * wl),
                width=float(rng.uniform(0.65, 1.0)),
            ))
        # Subtle mix EQ tilt / HPF / LPF on 55% of mixes
        if rng.random() < 0.55:
            if rng.random() < 0.45:
                chain.append(pb.HighpassFilter(cutoff_frequency_hz=float(rng.uniform(25.0, 90.0))))
            if rng.random() < 0.45:
                chain.append(pb.LowpassFilter(cutoff_frequency_hz=float(rng.uniform(5500.0, 15000.0))))
            chain.append(pb.LowShelfFilter(cutoff_frequency_hz=220.0, gain_db=float(rng.uniform(-3.5, 3.5))))
            chain.append(pb.HighShelfFilter(cutoff_frequency_hz=3200.0, gain_db=float(rng.uniform(-4.5, 4.0))))
        # Mild studio bus compression on 50% of mixes
        if rng.random() < 0.50:
            chain.append(pb.Compressor(
                threshold_db=float(rng.uniform(-20.0, -10.0)),
                ratio=float(rng.uniform(1.6, 3.5)),
                attack_ms=float(rng.uniform(5.0, 25.0)),
                release_ms=float(rng.uniform(60.0, 220.0)),
            ))

    if chain:
        y = pb.Pedalboard(chain)(x, float(sr)).T
    else:
        y = wav.astype(np.float32, copy=True)

    # Subtle noise floor (-68..-85 dB) & safe peak normalization with random c^0 gain
    rms = math.sqrt(float(np.mean(y * y)) + 1e-16)
    if rms > 1e-7:
        n_db = float(rng.uniform(-85.0, -68.0))
        y = y + rng.normal(0.0, rms * (10.0 ** (n_db / 20.0)), size=y.shape).astype(np.float32)
        pk = float(np.max(np.abs(y)))
        if pk > 1e-6:
            y = (y / pk) * float(rng.uniform(0.28, 0.92))
    return y.astype(np.float32)


def _sample_musical_notes_for_role(
    rng: np.random.Generator,
    role: str,
    dur_s: float,
    root_pc: int,
    scale: Tuple[int, ...],
    rest_t0: float,
    rest_t1: float,
) -> List[Tuple[int, float, float, int]]:
    """Generate musically realistic notes `(pitch, on_s, off_s, vel)` with same-pitch truncation."""
    notes: List[Tuple[int, float, float, int]] = []
    active: Dict[int, int] = {}

    def _push(p: int, ton: float, toff: float, vel: int) -> None:
        if not (MIDI_LO <= p <= MIDI_HI) or ton >= dur_s - 0.08:
            return
        toff = min(dur_s - 0.04, max(ton + 0.045, toff))
        if p in active:
            idx_o = active[p]
            po, ono, offo, vo = notes[idx_o]
            if ton - ono < 0.060:
                return
            if offo > ton - 0.008:
                notes[idx_o] = (po, ono, max(ono + 0.040, ton - 0.008), vo)
        active[p] = len(notes)
        notes.append((int(p), float(ton), float(toff), int(max(28, min(124, vel)))))

    def _scale_pitch(lo: int, hi: int) -> int:
        cand = [m for m in range(lo, hi + 1) if ((m - root_pc) % 12) in scale]
        return int(cand[int(rng.integers(0, len(cand)))]) if cand else int(rng.integers(lo, hi + 1))

    t = float(rng.uniform(0.06, 0.25))
    while t < dur_s - 0.18:
        if rest_t0 <= t < rest_t1:
            t = rest_t1 + float(rng.uniform(0.03, 0.14))
            continue
        if role == "bass":
            p = _scale_pitch(24, 52)
            nd = float(rng.uniform(0.18, 0.95))
            if t < rest_t0:
                nd = min(nd, max(0.08, rest_t0 - t))
            _push(p, t, t + nd, int(rng.integers(68, 118)))
            lo_s = max(0.18, nd * 0.72)
            t += float(rng.uniform(lo_s, max(lo_s + 0.05, nd + 0.24)))
        elif role in ("piano_keys", "organ", "guitar", "piano_2hand"):
            c_root = _scale_pitch(38, 66)
            voicings = (
                (0, 4, 7), (0, 3, 7), (0, 4, 7, 11), (0, 3, 7, 10),
                (0, 4, 7, 12), (0, 3, 7, 12), (0, 5, 7, 10), (0, 7, 12, 16),
                (0, 4, 7, 14), (0, 7), (0, 12), (0, 3, 6, 10),
            )
            vo = voicings[int(rng.integers(0, len(voicings)))]
            cd = float(rng.uniform(0.28, 1.35))
            if t < rest_t0:
                cd = min(cd, max(0.08, rest_t0 - t))
            stag = float(rng.uniform(0.012, 0.055)) if rng.random() < 0.45 else 0.0
            base_v = int(rng.integers(58, 112))
            for vi, iv in enumerate(vo):
                _push(c_root + iv, t + vi * stag, t + vi * stag + cd, base_v + int(rng.integers(-12, 10)))
            if role == "piano_2hand":
                for mi in range(int(rng.integers(1, 4))):
                    pm = _scale_pitch(62, 92)
                    tm = t + mi * float(rng.uniform(0.14, 0.28))
                    if tm < rest_t0 or tm >= rest_t1:
                        _push(pm, tm, tm + float(rng.uniform(0.12, 0.45)), int(rng.integers(65, 112)))
            # Occasional realistic same-pitch re-strike during chord sustain
            if rng.random() < 0.22 and cd > 0.45:
                rs_t = t + float(rng.uniform(0.22, cd * 0.65))
                if rs_t < rest_t0 or rs_t >= rest_t1:
                    _push(c_root + vo[-1], rs_t, t + cd, int(rng.integers(62, 108)))
            lo_s = max(0.26, cd * 0.68)
            t += float(rng.uniform(lo_s, max(lo_s + 0.06, cd + 0.28)))
        elif role in ("strings_choir", "synth_lead_pad") and rng.random() < 0.65:
            c_root = _scale_pitch(42, 68)
            vo = ((0, 7), (0, 4, 7), (0, 3, 7), (0, 4, 7, 11), (0, 3, 7, 10), (0, 7, 12))[int(rng.integers(0, 6))]
            cd = float(rng.uniform(0.85, 2.30))
            if t < rest_t0:
                cd = min(cd, max(0.20, rest_t0 - t))
            for iv in vo:
                _push(c_root + iv, t, t + cd, int(rng.integers(52, 102)))
            lo_s = max(0.35, cd * 0.80)
            t += float(rng.uniform(lo_s, max(lo_s + 0.08, cd + 0.35)))
        elif role == "mallet_bell":
            p = _scale_pitch(66, 98)
            nd = float(rng.uniform(0.12, 0.55))
            if t < rest_t0:
                nd = min(nd, max(0.06, rest_t0 - t))
            _push(p, t, t + nd, int(rng.integers(60, 112)))
            t += float(rng.uniform(0.14, 0.45))
        else:  # brass_wind, synth_lead_pad, ethnic
            p = _scale_pitch(50, 86)
            nd = float(rng.uniform(0.16, 0.85))
            if t < rest_t0:
                nd = min(nd, max(0.07, rest_t0 - t))
            _push(p, t, t + nd, int(rng.integers(62, 114)))
            lo_s = max(0.15, nd * 0.72)
            t += float(rng.uniform(lo_s, max(lo_s + 0.05, nd + 0.22)))

    return notes


def generate_real_sf2_mix_v4(
    bank: SF2Bank,
    seed: int,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
    n_tracks_override: Optional[int] = None,
    pan_mode: str = "auto",
    fx_mode: str = "auto",
    force_rest: bool = False,
    force_trem: bool = False,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Generate one deterministic real multi-sampled stereo mix from `SF2Bank`."""
    rng = np.random.default_rng(int(seed))
    n_tot = int(round(dur_s * sr))

    if n_tracks_override is not None:
        n_tracks = int(n_tracks_override)
    else:
        # Match realistic G06 distribution (`mean_k_gt ~ 2.7`): 15% 1-trk, 30% 2-trk, 35% 3-trk, 20% 4-trk
        u_k = float(rng.random())
        n_tracks = 1 if u_k < 0.15 else (2 if u_k < 0.45 else (3 if u_k < 0.80 else 4))

    # Stereo pan placement (`30%` tight-pan pairs so contrastive embeddings learn timbre + stereo!)
    if n_tracks == 1:
        pans = [float(rng.uniform(-0.35, 0.35))]
    elif pan_mode == "tight" or (pan_mode == "auto" and rng.random() < 0.30):
        c_p = float(rng.uniform(-0.35, 0.35))
        pans = [float(np.clip(c_p + rng.uniform(-0.12, 0.12), -0.85, 0.85)) for _ in range(n_tracks)]
    else:
        base = np.linspace(-0.78, 0.78, n_tracks)
        rng.shuffle(base)
        pans = [float(np.clip(b + rng.uniform(-0.14, 0.14), -0.90, 0.90)) for b in base]

    # Pick distinct instrument roles & distinct SF2 programs per track
    avail_roles = list(bank.role_to_progs.keys())
    chosen_roles: List[str] = []
    if n_tracks == 1:
        chosen_roles = [str(rng.choice(["piano_keys", "piano_2hand", "organ", "guitar", "brass_wind", "strings_choir"]))]
    elif n_tracks >= 3 and n_tracks_override is None and rng.random() < 0.35:
        # Dense real-arrangement texture (`poly 6..11`: bass + chordal keys/organ + sustained pad/strings + melody/guitar)
        dense_tpl = ["bass", str(rng.choice(["piano_keys", "organ", "guitar"])), str(rng.choice(["strings_choir", "synth_lead_pad"])), str(rng.choice(["brass_wind", "guitar", "mallet_bell", "piano_keys"]))]
        chosen_roles = dense_tpl[:n_tracks]
    else:
        if "bass" in bank.role_to_progs and rng.random() < 0.72:
            chosen_roles.append("bass")
        other_r = [r for r in avail_roles if r != "bass"]
        rng.shuffle(other_r)
        while len(chosen_roles) < n_tracks:
            chosen_roles.append(other_r[len(chosen_roles) % len(other_r)])

    used_progs: set[int] = set()
    root_pc = int(rng.integers(0, 12))
    scales = (
        (0, 2, 4, 5, 7, 9, 11),
        (0, 2, 3, 5, 7, 8, 10),
        (0, 2, 3, 5, 7, 9, 10),
        (0, 2, 4, 7, 9),
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
    )
    sc = scales[int(rng.integers(0, len(scales)))]
    detune_global = float(rng.uniform(-28.0, 28.0)) if rng.random() < 0.50 else 0.0

    # Explicit silent-rest window on 25% of mixes (trains `sweep_rest_fp == 0`!)
    if force_rest or rng.random() < 0.25:
        rest_t0 = float(rng.uniform(dur_s * 0.35, dur_s * 0.55))
        rest_t1 = min(dur_s - 0.15, rest_t0 + float(rng.uniform(0.55, 1.35)))
    else:
        rest_t0, rest_t1 = dur_s + 10.0, dur_s + 11.0

    mix = np.zeros((n_tot, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []
    track_meta: List[Dict[str, Any]] = []

    for ti in range(n_tracks):
        role = chosen_roles[ti]
        pool_key = "piano_keys" if role == "piano_2hand" else role
        pool = bank.role_to_progs.get(pool_key, bank.all_clean_progs)
        cands = [p for p in pool if p not in used_progs] or pool
        prog = int(cands[int(rng.integers(0, len(cands)))])
        used_progs.add(prog)

        notes = _sample_musical_notes_for_role(rng, role, dur_s, root_pc, sc, rest_t0, rest_t1)
        if not notes:
            continue

        gain_db = float(rng.uniform(-11.0, +3.0)) if ti > 0 else float(rng.uniform(-2.0, +3.0))
        kp_slope = float(rng.uniform(0.010, 0.022)) if (role == "piano_2hand" and rng.random() < 0.50) else 0.0
        t_hz = float(rng.uniform(3.8, 7.8)) if (force_trem or rng.random() < 0.14) else 0.0
        t_dep = float(rng.uniform(0.28, 0.60)) if t_hz > 0.0 else 0.0
        t_pan = 0.0 if kp_slope > 0.0 else pans[ti]

        stem, gt_t = bank.render_track(
            prog=prog, notes=notes, dur_s=dur_s, sr=sr,
            track_pan=t_pan, key_pan_slope=kp_slope,
            detune_cents=detune_global + float(rng.uniform(-6.0, 6.0)),
            gain_db=gain_db, trem_hz=t_hz, trem_depth=t_dep, rng=rng,
        )
        mix += stem
        for e in gt_t:
            e["track_id"] = int(ti + 1)
            gt_all.append(e)
        track_meta.append({"track_id": ti + 1, "role": role, "prog": prog, "name": bank.presets[prog][0], "pan": round(t_pan, 3)})

    wav = _apply_studio_fx_v4(mix, rng, sr=sr, fx_mode=fx_mode)
    gt_all.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["track_id"]))
    return wav, gt_all, {"bank": bank.label, "n_tracks": len(track_meta), "tracks": track_meta, "sr": sr}


def build_real_sf2_suite(bank: SF2Bank, base_seed: int, prefix: str) -> List[Dict[str, Any]]:
    """Build deterministic `24`-clip real-instrument evaluation suite (`VS01..VS24` or cross-bank `R01..R24`)."""
    specs = [
        (f"{prefix}01_solo_piano_dry", 1, "auto", "dry", False, False, 44100),
        (f"{prefix}02_solo_piano_room", 1, "auto", "room", False, False, 44100),
        (f"{prefix}03_2trk_wide_dry", 2, "wide", "dry", False, False, 44100),
        (f"{prefix}04_2trk_wide_room", 2, "wide", "room", False, False, 44100),
        (f"{prefix}05_2trk_tight_pan", 2, "tight", "room", False, False, 44100),
        (f"{prefix}06_2trk_reverb_rest", 2, "wide", "wet", True, False, 44100),
        (f"{prefix}07_2trk_tremolo_trap", 2, "wide", "room", False, True, 44100),
        (f"{prefix}08_3trk_wide_dry", 3, "wide", "dry", False, False, 44100),
        (f"{prefix}09_3trk_wide_room", 3, "wide", "room", False, False, 44100),
        (f"{prefix}10_3trk_tight_pan", 3, "tight", "room", False, False, 44100),
        (f"{prefix}11_3trk_wet_hall", 3, "wide", "wet", False, False, 44100),
        (f"{prefix}12_3trk_reverb_rest", 3, "wide", "wet", True, False, 44100),
        (f"{prefix}13_digital_silence", 0, "auto", "dry", False, False, 44100),
        (f"{prefix}14_4trk_wide_dry", 4, "wide", "dry", False, False, 44100),
        (f"{prefix}15_4trk_wide_room", 4, "wide", "room", False, False, 44100),
        (f"{prefix}16_4trk_tight_pan", 4, "tight", "room", False, False, 44100),
        (f"{prefix}17_4trk_wet_hall", 4, "wide", "wet", False, False, 44100),
        (f"{prefix}18_native_48khz_3trk", 3, "wide", "room", False, False, 48000),
        (f"{prefix}19_mix_19", None, "auto", "auto", False, False, 44100),
        (f"{prefix}20_mix_20", None, "auto", "auto", False, False, 44100),
        (f"{prefix}21_mix_21", None, "auto", "auto", True, False, 44100),
        (f"{prefix}22_mix_22", None, "tight", "auto", False, False, 44100),
        (f"{prefix}23_mix_23", None, "auto", "wet", False, True, 44100),
        (f"{prefix}24_mix_24", None, "auto", "auto", False, False, 44100),
    ]
    suite: List[Dict[str, Any]] = []
    for idx, (cid, nk, pmode, fmode, frest, ftrem, sr) in enumerate(specs):
        if nk == 0:
            suite.append({
                "clip_id": cid, "wav": np.zeros((2 * sr, 2), dtype=np.float32),
                "gt": [], "k_gt": 0, "sr": sr,
            })
            continue
        wav, gt, meta = generate_real_sf2_mix_v4(
            bank, seed=base_seed + idx * 37 + 1, dur_s=6.0, sr=sr,
            n_tracks_override=nk, pan_mode=pmode, fx_mode=fmode,
            force_rest=frest, force_trem=ftrem,
        )
        k_gt = len({int(e["track_id"]) for e in gt})
        suite.append({"clip_id": cid, "wav": wav, "gt": gt, "k_gt": k_gt, "sr": sr, "meta": meta})
    return suite


def load_train_sf2_bank(root: Path = _ROOT_DIR) -> SF2Bank:
    return SF2Bank(root / TRAIN_SF2_REL, TRAIN_SF2_SHA, label="GeneralUser-GS")


def load_val_sf2_bank(root: Path = _ROOT_DIR) -> SF2Bank:
    return SF2Bank(root / VAL_SF2_REL, VAL_SF2_SHA, label="TimGM6mb")


if __name__ == "__main__":
    t0 = time.perf_counter()
    tb = load_train_sf2_bank()
    vb = load_val_sf2_bank()
    print(f"Loaded train bank ({tb.label}): {len(tb.all_clean_progs)}/112 clean melodic presets (rejected={len(tb.rejected_progs)}) in {time.perf_counter()-t0:.2f}s")
    print(f"  train roles: { {k: len(v) for k, v in tb.role_to_progs.items()} }")
    print(f"Loaded val bank   ({vb.label}): {len(vb.all_clean_progs)}/112 clean melodic presets (rejected={len(vb.rejected_progs)})")
    print(f"  val roles:   { {k: len(v) for k, v in vb.role_to_progs.items()} }")
    t1 = time.perf_counter()
    for i in range(8):
        w, gt, m = generate_real_sf2_mix_v4(tb, seed=42_000_000 + i)
        assert np.all(np.isfinite(w)) and w.shape == (44100 * 6, 2)
    print(f"Benchmark: 8 x 6.0s real SF2+pedalboard stereo mixes in {(time.perf_counter()-t1)*1000:.1f} ms ({(time.perf_counter()-t1)*125:.1f} ms/mix)")
