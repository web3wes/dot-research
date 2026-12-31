#!/usr/bin/env python3
"""Central model registry & SHA-256-verified GitHub Release downloader for `dot-research`."""
from __future__ import annotations

import hashlib
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
RELEASE_TAG = "v0.2.0-preview"
RELEASE_BASE_URL = f"https://github.com/web3wes/dot-research/releases/download/{RELEASE_TAG}"

# All 6 official parity checkpoints attached to Release `v0.2.0-preview`.
# Every download is strictly SHA-256 verified before moving into the local cache.
MODEL_REGISTRY: Dict[str, Dict[str, object]] = {
    "b4_tier2_zeeman": {
        "filename": "b4_tier2_zeeman_best.pt",
        "sha256": "737c7723e25aa29b6df9c7b612f4276f4e8e8f7e2b25413406fc4a581ea66a68",
        "size_bytes": 43066764,
        "description": "Default polyphonic transcriber (StereoHarmNetV7Tier2: CausalEwald + NoPE + Zeeman-Huginn)",
    },
    "b4_sepfree_6b": {
        "filename": "b4_sepfree_6b_best.pt",
        "sha256": "701dca5e31b3c79999d755358de862d0fbc2b5b4a5e7c23d8bda5f8a1cbfdac1",
        "size_bytes": 41520627,
        "description": "Stage 6B Arm 3 separator-free & wide-chorus polyphonic transcriber (StereoHarmNetV7Universal)",
    },
    "b4_da_v3": {
        "filename": "b4_da_pathc_v3_best.pt",
        "sha256": "1c523eb2ad6534eecabe85e29c93134bbfa146d415ecc51ee93c18fb2f8ba824",
        "size_bytes": 41520091,
        "description": "100% synthetic + open-academic Stage 4A polyphonic transcriber & Stage-2 note anchor",
    },
    "h1_v8b_adj": {
        "filename": "h1_v8b_adj_best.pt",
        "sha256": "88ed40aee04b65706ef34787e5089c0af06f046407d8a852c95b8fcfbfcebdad",
        "size_bytes": 44413425,
        "description": "Frozen 92-key Stage 3.2A stereo core encoder for Stage-2 timbre clustering",
    },
    "h1_v8_step3_6b": {
        "filename": "h1_v8_step3_6b_best.pt",
        "sha256": "00bff818b0f4952a251c8ed66c51c22bf16303eb5946e3e7bba3d63bfb4a5968",
        "size_bytes": 6720245,
        "description": "Stage 6B pitch-register-invariant 64-D dry-timbre head (Stage-2 backend `r71_h1_v8_6b`)",
    },
    "h1_v8_step3_v10": {
        "filename": "h1_v8_step3_full_best.pt",
        "sha256": "8e5db1fbb7eed4d04390d27dd83a50841fc11d718d8c77a5dfa30a6d78387e51",
        "size_bytes": 6719575,
        "description": "100% synthetic v1.0 64-D dry-timbre head (Stage-2 backend `r71_h1_v8`)",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def default_cache_dir() -> Path:
    env_override = os.environ.get("DOT_RESEARCH_CACHE", "").strip()
    if env_override:
        return Path(env_override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "dot-research"
    return Path.home() / ".cache" / "dot-research"


def resolve_model_asset(
    model_key: str,
    *,
    explicit_path: Optional[str] = None,
    skip_sha_check: bool = False,
) -> Tuple[Path, str]:
    """Resolve a registered checkpoint locally or auto-download + SHA-256 verify it from GitHub Releases."""
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p, sha256_file(p)

    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key {model_key!r}; expected one of {sorted(MODEL_REGISTRY.keys())}")
    entry = MODEL_REGISTRY[model_key]
    filename = str(entry["filename"])
    expected_sha = str(entry["sha256"])
    size_mb = float(entry["size_bytes"]) / 1e6
    url = f"{RELEASE_BASE_URL}/{filename}"

    # Check candidate local directories before downloading
    cand_dirs = [REPO_ROOT / "models"]
    env_models = os.environ.get("DOT_MODELS_DIR", "").strip()
    if env_models:
        cand_dirs.insert(0, Path(env_models).expanduser().resolve())
    cache_models_dir = default_cache_dir() / "models"
    cand_dirs.append(cache_models_dir)

    for d in cand_dirs:
        cand = d / filename
        if cand.is_file():
            sha = sha256_file(cand)
            if skip_sha_check or sha == expected_sha:
                return cand, sha
            print(
                f"[dot-research] Cached {filename} SHA mismatch ({sha[:12]}... != {expected_sha[:12]}...); re-downloading.",
                file=sys.stderr,
            )

    target_dir = Path(env_models).expanduser().resolve() if env_models else cache_models_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / filename
    tmp_path = target_path.with_suffix(".pt.part")

    print(f"[dot-research] Downloading {filename} ({size_mb:.1f} MB) from Release {RELEASE_TAG}...", file=sys.stderr)
    print(f"  URL: {url}", file=sys.stderr)

    req = urllib.request.Request(url, headers={"User-Agent": f"dot-research/{RELEASE_TAG}"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out_f:
            total = int(resp.headers.get("Content-Length") or entry["size_bytes"])
            downloaded = 0
            last_pct = -1
            while True:
                buf = resp.read(1 << 18)
                if not buf:
                    break
                out_f.write(buf)
                downloaded += len(buf)
                if total > 0:
                    pct = int((100 * downloaded) // total)
                    if pct >= last_pct + 25 or pct == 100:
                        print(f"  ... {pct}% ({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB)", file=sys.stderr)
                        last_pct = pct
    except (urllib.error.URLError, OSError) as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download {filename} from {url}: {exc}\n"
            f"You can also download it manually from https://github.com/web3wes/dot-research/releases/tag/{RELEASE_TAG} "
            f"into {target_dir}."
        ) from exc

    sha = sha256_file(tmp_path)
    if (not skip_sha_check) and sha != expected_sha:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded {filename} failed SHA-256 verification!\n"
            f"  Expected: {expected_sha}\n"
            f"  Actual:   {sha}"
        )

    tmp_path.replace(target_path)
    print(f"[dot-research] Verified SHA-256 ({sha[:16]}...) -> {target_path}", file=sys.stderr)
    return target_path, sha
