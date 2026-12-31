"""Keep earlier runs out of the current MIDI arrangement."""
import json
from pathlib import Path


def reported_midis(folder, tracks, *, packaged=False):
    files = []
    seen = set()
    for track in tracks:
        ref = track["midi" if packaged else "midi_file"]
        if ref is None:
            continue
        path = Path(ref)
        parent = Path("midi/tracks") if packaged else Path(".")
        if path.parent != parent or path.suffix.lower() != ".mid":
            raise ValueError(f"Unexpected track path {ref!r}")
        if path.name.casefold() in seen:
            raise ValueError(f"Repeated MIDI reference {ref}")
        seen.add(path.name.casefold())
        source = folder / path.name
        if not source.is_file() or not source.stat().st_size:
            raise FileNotFoundError(f"Missing or empty track {source}")
        files.append(source)
    return files


def ardour_midis(folder):
    folder = Path(folder).resolve()
    manifest = folder.parent.parent / "manifest.json"
    if folder.parts[-2:] == ("midi", "tracks") and manifest.is_file():
        data = json.loads(manifest.read_text(encoding="utf-8-sig"))
        return reported_midis(folder, data["tracks"], packaged=True)
    report = folder.parent / "v6_midi_and_fx_report.json"
    if folder.name == "tracks" and report.is_file():
        data = json.loads(report.read_text(encoding="utf-8-sig"))
        if "tracks" in data:  # Legacy reports contain only aggregate metrics.
            return reported_midis(folder, data["tracks"])
    return sorted(folder.glob("*.mid"))
