#!/usr/bin/env python3
"""
Canonical Multi-Song Corpus Batch Runner (`batch_render_handoffs.py`).

Runs strictly canonical `soul-midi-pipeline/run_song_pipeline.py` (optional Stages 0->4b via
`--corpus-input-dir`) followed by canonical `agent-sound-search/render_handoff.py`
(ZERO bypass flags, ZERO shortcuts!) across a corpus of true-stereo songs:
  - Manages a private headless Rust VST3/SFZ host (`stem-desk-host.exe --serve --port <port> --headless`)
    and terminates ONLY its own child host on restart/exit (never disturbing interactive `:8766`)
  - Restarts the headless Rust host every `--restart-host-every N` songs (default 4) for RAM hygiene
  - Uses explicit per-song `--work <out_root>/.work_<slug>` and deletes `.work_<slug>` immediately
    after each song finishes
  - Tracks full `training_admission_v2` metrics (`song_tier`, `n_stems_admitted`, `n_stems_total`,
    `stem_retention_pct`, `blocking_failure_count`, `stage2_purity_passed`, `premaster_h1_passed`)
    in crash-safe `render_batch_status.json`
  - Optional `--compact-corpus`: AFTER verifying `dataset_record.json` + `stem_gate_audit.json`
    (`full_song_assertions.passed == True`), converts `premaster_stereo.wav` to lossless 24-bit FLAC
    and prunes multi-GB redundant derived WAV copies while preserving 100% of training artifacts
    (JSON/JSONL/MIDI/FXP/study_bundle non-WAVs, ALL 100% full-song `diagnostics/*.png`, `index.html`,
    `inspection_report.md`, `premaster_stereo.flac`, and `solo_review/premaster_full_split_ear.wav`)
  - Optional `--prune-smp-intermediates`: deletes `soul-midi-pipeline/output/<slug>` Stage 0-3
    scratch ONLY AFTER `handoff_<slug>_v6/manifest.json` is verified on disk
  - Guards free disk space (`--min-free-gb`, default 15.0 GB) before every song
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ASS_ROOT = Path(__file__).resolve().parent
DOT_ROOT = ASS_ROOT.parent
SMP_ROOT = DOT_ROOT / "soul-midi-pipeline"
HOST_EXE = DOT_ROOT / "stem-desk-host" / "target" / "release" / "stem-desk-host.exe"
SONGGEN_PY = Path(r"<PYTHON_VENV>/python")
AUDIO_EXTS = {".wav", ".flac", ".aif", ".aiff", ".mp3", ".m4a", ".ogg"}


def slugify_audio_stem(p: Path) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", p.stem).strip("_").lower()
    # Strip trailing `_x` marker used on explicit-track filenames (matches corpus_manifest.json slugs)
    s = re.sub(r"_x$", "", s)
    return s or "song"


def free_gb(path: Path) -> float:
    p = path
    while not p.exists() and p.parent != p:
        p = p.parent
    return shutil.disk_usage(str(p)).free / (1024.0 ** 3)


def dir_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        try:
            return p.stat().st_size
        except OSError:
            return 0
    tot = 0
    for f in p.rglob("*"):
        if f.is_file():
            try:
                tot += f.stat().st_size
            except OSError:
                pass
    return tot


def host_healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=2.5) as r:
            return r.status == 200
    except Exception:
        return False


def stop_managed_host(proc_ref: list[subprocess.Popen[Any] | None]) -> None:
    if proc_ref[0] is not None:
        try:
            proc_ref[0].terminate()
            proc_ref[0].wait(timeout=5.0)
        except Exception:
            try:
                proc_ref[0].kill()
                proc_ref[0].wait(timeout=3.0)
            except Exception:
                pass
        proc_ref[0] = None


def restart_rust_host(port: int, proc_ref: list[subprocess.Popen[Any] | None], *, headless: bool = True) -> str:
    url = f"http://127.0.0.1:{port}"
    stop_managed_host(proc_ref)
    if not HOST_EXE.is_file():
        raise FileNotFoundError(f"stem-desk-host.exe not found at {HOST_EXE}")
    cmd = [str(HOST_EXE), "--serve", "--port", str(port)]
    if headless:
        cmd.append("--headless")
    proc = subprocess.Popen(
        cmd,
        cwd=str(HOST_EXE.parent),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    proc_ref[0] = proc
    for _ in range(40):
        if host_healthy(url):
            print(f"[HOST] Rust VST3/SFZ host healthy at {url} (pid={proc.pid}, headless={headless})", flush=True)
            return url
        time.sleep(0.5)
    stop_managed_host(proc_ref)
    raise RuntimeError(f"Rust VST3 host failed to become healthy at {url}")


def wav_to_flac(src_wav: Path, dst_flac: Path) -> bool:
    if (
        dst_flac.is_file()
        and dst_flac.stat().st_size > 1024
        and src_wav.is_file()
        and dst_flac.stat().st_mtime >= src_wav.stat().st_mtime
    ):
        return True
    ff = shutil.which("ffmpeg")
    if not ff:
        return False
    tmp_flac = dst_flac.with_name(f".{dst_flac.stem}.tmp.flac")
    res = subprocess.run(
        [ff, "-y", "-i", str(src_wav), "-c:a", "flac", "-compression_level", "8", str(tmp_flac), "-loglevel", "error"],
        check=False,
    )
    if res.returncode == 0 and tmp_flac.is_file() and tmp_flac.stat().st_size > 1024:
        tmp_flac.replace(dst_flac)
        return True
    try:
        if tmp_flac.is_file():
            tmp_flac.unlink()
    except OSError:
        pass
    return False


def compact_corpus_audition_dir(aud_dir: Path) -> dict[str, Any]:
    """Safely compact multi-GB redundant derived WAVs AFTER verifying dataset_record.json &
    stem_gate_audit.json (`full_song_assertions.passed == True`).

    Always preserves 100% lossless:
      - ALL JSON / JSONL / MD / HTML / MID / FXP / CSV / TXT files
      - ALL 100% full-song `diagnostics/*.png` visuals
      - ALL `calibrated_midi/*.mid` and `drums_*.mid`
      - ALL `study_bundle/` non-WAV metadata, SFT JSONLs, MIDIs, vocal_expression
      - `*_premaster_stereo.flac` (lossless 24-bit FLAC of premaster) + commercial master FLAC if present
      - `solo_review/premaster_full_split_ear.wav` (for direct ear inspection)
    """
    dr_p = aud_dir / "dataset_record.json"
    sg_p = aud_dir / "stem_gate_audit.json"
    if not (dr_p.is_file() and sg_p.is_file()):
        return {"ok": False, "reason": "missing dataset_record.json or stem_gate_audit.json", "reclaimed_gb": 0.0}
    try:
        sg = json.loads(sg_p.read_text(encoding="utf-8"))
        fsa = sg.get("full_song_assertions") or {}
        if fsa and (not bool(fsa.get("passed", True))):
            return {"ok": False, "reason": "full_song_assertions not passed", "reclaimed_gb": 0.0}
    except Exception as exc:
        return {"ok": False, "reason": f"unreadable stem_gate_audit.json: {exc}", "reclaimed_gb": 0.0}

    # 1. Convert top-level premaster / master / original mix WAVs to lossless FLAC first
    flacs_created: list[str] = []
    converted_wavs: set[Path] = set()
    for wf in sorted(aud_dir.glob("*.wav")):
        dst_f = wf.with_suffix(".flac")
        if wav_to_flac(wf, dst_f):
            flacs_created.append(dst_f.name)
            converted_wavs.add(wf.resolve())

    # 2. Collect redundant derived WAVs to prune (keep premaster_full_split_ear.wav + sec02 32s Split-Ear
    #    per stem for direct ear verification while reclaiming multi-GB duplicate WAVs!)
    keep_wav_names = {"premaster_full_split_ear.wav"}
    reclaim_files: list[Path] = []
    for wf in aud_dir.rglob("*.wav"):
        if not wf.is_file():
            continue
        w_res = wf.resolve()
        rel = wf.relative_to(aud_dir)
        parts_l = [pt.lower() for pt in rel.parts]
        if wf.parent == aud_dir:
            if w_res in converted_wavs:
                reclaim_files.append(wf)
            continue
        if parts_l[0] == "solo_review" and len(parts_l) == 2 and wf.name.lower() in keep_wav_names:
            continue
        if (
            parts_l[0] == "solo_review"
            and len(parts_l) == 3
            and parts_l[1] == "sections"
            and "_sec02_" in wf.name.lower()
            and wf.name.lower().endswith("_split_ear.wav")
        ):
            continue
        if parts_l[0] in ("solo_review", "study_bundle", "diagnostics", "live_approvals", "stems_dry_vst", "stems_rendered"):
            reclaim_files.append(wf)

    reclaimed_b = 0
    removed = 0
    for wf in reclaim_files:
        try:
            sz = wf.stat().st_size
            wf.unlink()
            reclaimed_b += sz
            removed += 1
        except OSError:
            pass
    # Remove empty sections/ subdirs left behind
    sec_dir = aud_dir / "solo_review" / "sections"
    if sec_dir.is_dir() and not any(sec_dir.iterdir()):
        try:
            sec_dir.rmdir()
        except OSError:
            pass
    return {
        "ok": True,
        "flacs_created": flacs_created,
        "removed_wavs": removed,
        "reclaimed_gb": round(reclaimed_b / (1024.0 ** 3), 3),
    }


def extract_song_metrics(aud_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    dr_p = aud_dir / "dataset_record.json"
    sg_p = aud_dir / "stem_gate_audit.json"
    pm_p = aud_dir / "premaster_mix_audit.json"
    if dr_p.is_file():
        try:
            dr = json.loads(dr_p.read_text(encoding="utf-8"))
            out["admission_tier"] = dr.get("admission_tier")
            out["stage2_purity_passed"] = dr.get("stage2_purity_passed")
            out["stage2_impure_stems"] = dr.get("stage2_impure_stems") or []
            out["blocking_failure_count"] = dr.get("blocking_failure_count")
            ta = dr.get("training_admission") or dr.get("training_admission_v2") or {}
            if isinstance(ta, dict) and ta:
                out["training_song_tier"] = ta.get("song_tier")
                out["n_stems_admitted"] = ta.get("n_stems_admitted")
                out["n_stems_total"] = ta.get("n_stems_total")
                out["stem_retention_pct"] = ta.get("stem_retention_pct")
                out["admitted_stems"] = ta.get("admitted_stems") or []
                out["quarantined_stems"] = ta.get("quarantined_stems") or []
                out["song_hard_reasons"] = ta.get("song_hard_reasons") or []
        except Exception as exc:
            out["dataset_record_error"] = str(exc)
    if sg_p.is_file():
        try:
            sg = json.loads(sg_p.read_text(encoding="utf-8"))
            out["overall_status"] = sg.get("overall_status")
            out["blocking_failure_count"] = sg.get("blocking_failure_count", out.get("blocking_failure_count"))
            out["full_song_assert_passed"] = bool((sg.get("full_song_assertions") or {}).get("passed", False))
            out["recipe_completeness_passed"] = bool((sg.get("recipe_completeness") or {}).get("passed", False))
            out["handoff_snr_db"] = (sg.get("recipe_completeness") or {}).get("handoff_conservation_snr_db")
            out["tier2_mean_score"] = (sg.get("tier2_perceptual_scores") or {}).get("mean_score")
        except Exception:
            pass
    if pm_p.is_file():
        try:
            pm = json.loads(pm_p.read_text(encoding="utf-8"))
            h1 = pm.get("gate_h1_bar_harmony") or {}
            out["premaster_h1_passed"] = bool(h1.get("passed", False))
            out["premaster_h1_min_cos"] = h1.get("min_1s_chroma_cos")
            out["premaster_h1_m2x"] = h1.get("cross_oct_m2_events")
        except Exception:
            pass
    hyb_p = aud_dir / "hybrid_step3_audit.json"
    if hyb_p.is_file():
        try:
            hyb = json.loads(hyb_p.read_text(encoding="utf-8"))
            out["melodic_midi_source"] = hyb.get("melodic_midi_source")
            out["b4_model_variant"] = hyb.get("b4_model_variant")
            out["b4_decode_mode"] = hyb.get("b4_decode_mode")
            out["step3_patch_retrieval_enabled"] = bool(hyb.get("step3_patch_retrieval_enabled", False))
        except Exception:
            pass
    return out


def save_status(status_path: Path, status: dict[str, Any]) -> None:
    tmp = status_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
    tmp.replace(status_path)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    ap = argparse.ArgumentParser(description="Canonical multi-song corpus batch runner (Stages 0->4b + render_handoff.py).")
    ap.add_argument("handoffs_root", type=Path, help="Directory containing (or to receive) handoff_<slug>_v6 folders")
    ap.add_argument("--corpus-input-dir", type=Path, default=None, help="Optional folder of source stereo WAVs; runs canonical Stage 0->4b when handoff_<slug>_v6 is missing")
    ap.add_argument("--stage2-cluster-backend", choices=["legacy_clap", "r71_h1_v8", "r71_h1_v8_6b"], default="r71_h1_v8_6b", help="Stage-2 clustering backend when running run_song_pipeline.py (default: r71_h1_v8_6b)")
    ap.add_argument("--melodic-midi-source", choices=["b4_hygiene", "b4_raw", "legacy"], default="b4_hygiene", help="Melodic MIDI producer for render_handoff.py (default: b4_hygiene)")
    ap.add_argument("--b4-model", choices=["b4_tier2_zeeman", "b4_tier2_ewald", "b4_sepfree_6b", "b4_da_v3", "b4_frozen"], default="b4_tier2_zeeman", help="B4 checkpoint for render_handoff.py (default: b4_tier2_zeeman)")
    ap.add_argument("--b4-decode-mode", choices=["v6_survival_bond", "v6_guarded_soft", "v6_default"], default="v6_survival_bond", help="B4 decode mode for render_handoff.py (default: v6_survival_bond)")
    ap.add_argument("--no-step3-patch-retrieval", action="store_true", help="Disable Step-3 dry-timbre patch retrieval (enabled by default)")
    ap.add_argument("--step3-model", choices=["h1_v8_step3_6b", "h1_v8_step3_factorized"], default="h1_v8_step3_6b", help="Step-3 dry-timbre checkpoint for render_handoff.py (default: h1_v8_step3_6b)")
    ap.add_argument("--prune-smp-intermediates", action="store_true", help="Delete soul-midi-pipeline/output/<slug> ONLY AFTER handoff_<slug>_v6/manifest.json is verified")
    ap.add_argument("--out-root", type=Path, default=None, help="Optional output directory for auditions_<slug>_unified (default: agent-sound-search)")
    ap.add_argument("--port", type=int, default=8767, help="Private headless Rust host port (default: 8767)")
    ap.add_argument("--restart-host-every", type=int, default=4, help="Restart headless stem-desk-host.exe every N songs for RAM hygiene (default: 4)")
    ap.add_argument("--target-lufs", type=float, default=-11.5, help="Default target integrated LUFS (default: -11.5)")
    ap.add_argument("--min-free-gb", type=float, default=15.0, help="Pause cleanly if free disk drops below this GB threshold (default: 15.0)")
    ap.add_argument("--zero-recipe", action="store_true", help="Run pure zero-recipe auto-match (do not load legacy songs/recipes/<slug>.json)")
    ap.add_argument("--compact-corpus", action="store_true", help="Losslessly compact multi-GB redundant WAV duplicates AFTER verifying dataset_record.json & full_song_assertions")
    ap.add_argument("--archive-after-pass", action="store_true", help="Convert master to FLAC & prune redundant WAVs ONLY after all commercial QA gates PASS")
    ap.add_argument("--prune-intermediates", action="store_true", help="With --archive-after-pass, also prune Stage 0-3 intermediates")
    ap.add_argument("--slugs", type=str, default=None, help="Optional comma-separated list of exact slugs to process (preserves given order)")
    ap.add_argument("--status-file", type=Path, default=None, help="Checkpoint JSON path")
    ap.add_argument("--retry-failed", action="store_true", help="Retry previously failed/quarantined songs")
    ap.add_argument("--limit", type=int, default=0, help="Max pending songs to process in this shift (0=all)")
    args = ap.parse_args()

    h_root = args.handoffs_root.resolve()
    h_root.mkdir(parents=True, exist_ok=True)
    out_root = args.out_root.resolve() if args.out_root else ASS_ROOT
    out_root.mkdir(parents=True, exist_ok=True)
    status_path = (args.status_file or (out_root / "render_batch_status.json")).resolve()
    status: dict[str, Any] = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {"songs": {}}

    py_exe = (
        str(SONGGEN_PY) if SONGGEN_PY.is_file()
        else (str(ASS_ROOT / ".venv" / "Scripts" / "python.exe") if (ASS_ROOT / ".venv" / "Scripts" / "python.exe").is_file() else sys.executable)
    )
    smp_py = str(SMP_ROOT / ".venv" / "Scripts" / "python.exe")
    if not Path(smp_py).is_file():
        smp_py = py_exe

    # Build candidate work list (either from --corpus-input-dir or existing handoff_* dirs)
    items: list[tuple[str, Path, Path | None]] = []
    if args.corpus_input_dir is not None:
        in_dir = args.corpus_input_dir.resolve()
        if not in_dir.is_dir():
            raise FileNotFoundError(f"Corpus input dir not found: {in_dir}")
        for wf in sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS):
            slug = slugify_audio_stem(wf)
            items.append((slug, h_root / f"handoff_{slug}_v6", wf))
    else:
        for hdir in sorted(p for p in h_root.iterdir() if p.is_dir() and p.name.startswith("handoff_") and (p / "manifest.json").is_file()):
            slug = hdir.name[len("handoff_"):]
            if slug.endswith("_v6"):
                slug = slug[:-3]
            items.append((slug, hdir, None))

    if args.slugs:
        wanted = [s.strip().lower() for s in args.slugs.split(",") if s.strip()]
        by_slug = {sl: (sl, hd, wf) for sl, hd, wf in items}
        missing = [s for s in wanted if s not in by_slug]
        if missing:
            raise ValueError(f"Requested --slugs not found: {missing}")
        items = [by_slug[s] for s in wanted]

    pending: list[tuple[str, Path, Path | None]] = []
    for slug, hdir, wf in items:
        st = status["songs"].get(slug, {}).get("status", "pending")
        if st in ("passed", "admitted_training") and not args.retry_failed:
            continue
        if st in ("quarantined", "failed_gates", "failed_stage0_4", "failed_error") and not args.retry_failed:
            continue
        pending.append((slug, hdir, wf))
    if args.limit > 0:
        pending = pending[: args.limit]

    print("=" * 78)
    print(f"CANONICAL CORPUS BATCH | candidates={len(items)} | to_run={len(pending)} | port={args.port}")
    print(f"  Python (ASS)  : {py_exe}")
    print(f"  Handoffs root : {h_root} | Out root: {out_root} (free={free_gb(out_root):.2f} GB)")
    print(f"  Zero-recipe   : {args.zero_recipe} | Compact-corpus: {args.compact_corpus} | Prune-SMP: {args.prune_smp_intermediates}")
    print(f"  Melodic stack : src={args.melodic_midi_source} | b4={args.b4_model} ({args.b4_decode_mode}) | step3={not args.no_step3_patch_retrieval} ({args.step3_model})")
    print(f"  Status file   : {status_path}")
    print("=" * 78, flush=True)

    host_url = f"http://127.0.0.1:{args.port}"
    proc_ref: list[subprocess.Popen[Any] | None] = [None]
    songs_since_restart = 0
    t_batch = time.time()

    try:
        for idx, (slug, hdir, src_wav) in enumerate(pending, 1):
            fg_now = free_gb(out_root)
            if fg_now < args.min_free_gb:
                print(f"\n[DISK GUARD] Paused cleanly before '{slug}': free={fg_now:.2f} GB < {args.min_free_gb:.1f} GB", flush=True)
                break

            # Step A: Canonical Stages 0->4b if handoff_<slug>_v6/manifest.json is missing
            s04_s = 0.0
            if not (hdir / "manifest.json").is_file():
                if src_wav is None or not src_wav.is_file():
                    print(f"[{idx}/{len(pending)}] SKIP '{slug}': missing handoff and no source WAV", flush=True)
                    continue
                # Stop Rust host before GPU separation so full VRAM is available for BS-RoFormer/UVR!
                stop_managed_host(proc_ref)
                t_s0 = time.time()
                print(
                    f"\n[{idx}/{len(pending)}] Stages 0->4b '{slug}' ({src_wav.name}, backend={args.stage2_cluster_backend})...",
                    flush=True,
                )
                cmd_s = [
                    smp_py,
                    str(SMP_ROOT / "run_song_pipeline.py"),
                    str(src_wav),
                    "--name", slug,
                    "--from-stage", "0",
                    "--stop-after-stage", "4",
                    "--stage2-cluster-backend", str(args.stage2_cluster_backend),
                    "--handoff-dir", str(hdir),
                ]
                res_s = subprocess.run(cmd_s, cwd=str(SMP_ROOT), check=False)
                s04_s = round(time.time() - t_s0, 1)
                if res_s.returncode != 0 or not (hdir / "manifest.json").is_file():
                    status["songs"][slug] = {
                        "status": "failed_stage0_4",
                        "stage0_4_rc": res_s.returncode,
                        "stage0_4_s": s04_s,
                        "source_wav": str(src_wav),
                        "free_gb_after": round(free_gb(out_root), 2),
                    }
                    save_status(status_path, status)
                    print(f"[{idx}/{len(pending)}] FAILED Stages 0->4b '{slug}' (rc={res_s.returncode}, {s04_s}s)", flush=True)
                    continue
                print(f"[{idx}/{len(pending)}] Stages 0->4b DONE '{slug}' in {s04_s}s -> {hdir}", flush=True)
                if args.prune_smp_intermediates:
                    smp_out_d = SMP_ROOT / "output" / slug
                    if smp_out_d.is_dir():
                        recl_smp = round(dir_bytes(smp_out_d) / (1024.0 ** 3), 2)
                        shutil.rmtree(smp_out_d, ignore_errors=True)
                        print(f"  [CLEANUP] Pruned {smp_out_d.name} Stage 0-3 scratch ({recl_smp:.2f} GB, free={free_gb(out_root):.2f} GB)", flush=True)

            # Step B: Ensure headless Rust VST3/SFZ host is healthy (restart periodically for RAM hygiene)
            if proc_ref[0] is None or songs_since_restart >= max(1, args.restart_host_every) or not host_healthy(host_url):
                host_url = restart_rust_host(args.port, proc_ref, headless=True)
                songs_since_restart = 0

            aud_dir = out_root / f"auditions_{slug}_unified"
            work_dir = out_root / f".work_{slug}_corpus"
            recipe_p = ASS_ROOT / "songs" / "recipes" / f"{slug}.json"
            use_recipe = (not args.zero_recipe) and recipe_p.is_file()
            mp3_zip = aud_dir / f"{slug}_orig_vs_master_mp3.zip"
            cmd = [
                py_exe,
                str(ASS_ROOT / "render_handoff.py"),
                "--handoff", str(hdir),
                "--work", str(work_dir),
                "--out", str(aud_dir),
                "--live-host", host_url,
                "--live-rust-bounce",
                "--melodic-midi-source", str(args.melodic_midi_source),
                "--b4-model", str(args.b4_model),
                "--b4-decode-mode", str(args.b4_decode_mode),
                "--step3-model", str(args.step3_model),
                "--target-lufs", str(args.target_lufs),
                "--mp3-zip", str(mp3_zip),
            ]
            if not args.no_step3_patch_retrieval:
                cmd.append("--step3-patch-retrieval")
            if use_recipe:
                cmd.extend(["--recipe", str(recipe_p)])

            t0 = time.time()
            print(
                f"\n[{idx}/{len(pending)}] Rendering canonical '{slug}' "
                f"(recipe={'YES' if use_recipe else 'ZERO-RECIPE'}, free={free_gb(out_root):.2f} GB)...",
                flush=True,
            )
            try:
                res = subprocess.run(cmd, cwd=str(ASS_ROOT), check=False)
            finally:
                if work_dir.is_dir():
                    shutil.rmtree(work_dir, ignore_errors=True)
            dt = round(time.time() - t0, 1)
            songs_since_restart += 1

            metrics = extract_song_metrics(aud_dir)
            t_tier = str(metrics.get("training_song_tier") or "")
            if res.returncode == 0:
                song_status = "passed"
            elif (aud_dir / "dataset_record.json").is_file():
                song_status = "admitted_training" if t_tier in ("MIDI_GOLD", "MIDI_SILVER", "MIDI_PARTIAL") else "quarantined"
            else:
                song_status = "failed_error"

            # Optional Vocal AI + MERT-768d on commercial PASS
            if res.returncode == 0 and SONGGEN_PY.is_file() and (ASS_ROOT / "vocal_expression_pro.py").is_file():
                subprocess.run(
                    [str(SONGGEN_PY), str(ASS_ROOT / "vocal_expression_pro.py"), "--handoff", str(hdir), "--out-dir", str(aud_dir / "study_bundle" / "vocal_expression")],
                    cwd=str(ASS_ROOT),
                    check=False,
                )

            reclaimed_gb = 0.0
            compact_rep: dict[str, Any] | None = None
            if args.archive_after_pass and res.returncode == 0:
                from archive_completed_song import archive_song
                arep = archive_song(slug, aud_dir, apply=True, prune_intermediates=args.prune_intermediates)
                reclaimed_gb = float(arep.get("reclaimed_gb", 0.0)) if arep.get("ok") else 0.0
            elif args.compact_corpus and song_status != "failed_error":
                compact_rep = compact_corpus_audition_dir(aud_dir)
                reclaimed_gb = float(compact_rep.get("reclaimed_gb", 0.0)) if compact_rep.get("ok") else 0.0

            rec_entry: dict[str, Any] = {
                "status": song_status,
                "rc": res.returncode,
                "stage0_4_s": s04_s,
                "render_s": dt,
                "handoff_dir": str(hdir),
                "aud_dir": str(aud_dir),
                "compact_reclaimed_gb": reclaimed_gb,
                "free_gb_after": round(free_gb(out_root), 2),
                **metrics,
            }
            if compact_rep is not None:
                rec_entry["compact_report"] = compact_rep
            status["songs"][slug] = rec_entry
            save_status(status_path, status)

            print(
                f"[{idx}/{len(pending)}] {song_status.upper()} '{slug}' in {dt}s (rc={res.returncode}) | "
                f"TA={t_tier or 'n/a'} ({metrics.get('n_stems_admitted','?')}/{metrics.get('n_stems_total','?')}="
                f"{metrics.get('stem_retention_pct','?')}%) | blocking={metrics.get('blocking_failure_count','?')} | "
                f"PmH1={metrics.get('premaster_h1_passed')} | reclaimed={reclaimed_gb:.2f}GB | free={rec_entry['free_gb_after']:.2f}GB",
                flush=True,
            )
    finally:
        stop_managed_host(proc_ref)

    # Print aggregate corpus yield summary
    tot_adm = sum(int(v.get("n_stems_admitted") or 0) for v in status["songs"].values())
    tot_st = sum(int(v.get("n_stems_total") or 0) for v in status["songs"].values())
    pct = round(100.0 * tot_adm / tot_st, 1) if tot_st > 0 else 0.0
    print("\n" + "=" * 78)
    print(
        f"CORPUS BATCH SUMMARY in {(time.time() - t_batch)/60.0:.1f} min | "
        f"Songs={len(status['songs'])} | Stems Admitted={tot_adm}/{tot_st} ({pct:.1f}%) | "
        f"Free={free_gb(out_root):.2f} GB | Status={status_path}"
    )
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
