import json, math, os, sys, time, importlib.util
import multiprocessing as mp
from pathlib import Path
import numpy as np, soundfile as sf

FORBIDDEN = ("custodian_private", "external_eval", "general_separator_bank", "pairing.json", "composition.json")
def guard():
    def h(ev, args):
        if ev in ("open", "os.listdir", "os.scandir", "os.stat"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for b in FORBIDDEN:
                    if b in s: raise PermissionError(s)
    sys.addaudithook(h)

def load(n, p):
    sp = importlib.util.spec_from_file_location(n, str(p))
    m = importlib.util.module_from_spec(sp); sys.modules[n] = m; sp.loader.exec_module(m); return m

def worker(items, out_q):
    guard()
    br = Path(r"<DOT_WORKSPACE>\R71-Branch-G\branch")
    obs = load("s3b_w", br / "studies/G02_S3_dense_representation/g02_s3b_observer.py")
    par = obs.load_parents(verify_sha=True)
    cals = obs.build_calibrations(par)
    b1, s1b = par["b1"], par["s1b"]
    cfg_c0 = obs.S3bConfig(use_s3a_c1=False, use_s3b1_anchor=True, use_s3b2_lockout=False,
                           use_fp1_trem_oct=True, use_fp2_am_hall=True, use_fp3_wallach=True,
                           use_fp4_order=True, use_fp5_bass_rel=True, max_poly=8, f1_variant="D15")
    res = []
    for it in items:
        ap = Path(it["ap"]); sr = it["sr"]; sc = it["sc"]
        if ap.suffix == ".npy": wav = np.load(ap, allow_pickle=False).astype(np.float64) * sc
        else:
            w, sri = sf.read(str(ap), dtype="float64", always_2d=True)
            assert sri == sr
            wav = (np.repeat(w, 2, axis=1) if w.shape[1] == 1 else w[:, :2]) * sc
        bank = cals["bank48"] if sr == 48000 else cals["bank441"]
        cal = cals["cal48"] if it["ck"] == "48" else cals["cal441"]
        fe = s1b.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
        fe10 = obs.extract_10ms_stereo_front_end(bank, wav, b1._bloch6_from_z, int(b1.N_B), hop_s=0.010)
        ev, _ = obs.track_notes_g02s3b(wav, bank, cal, cfg=cfg_c0, return_frame_grid_100ms=False, parents=par, fe_in=fe, fe10_in=fe10)
        evc = [{"pitch_midi": int(e["pitch_midi"]), "onset_s": float(e["onset_s"]), "offset_s": float(e["offset_s"])} for e in ev]
        res.append((it["key"], evc))
    out_q.put(res)

if __name__ == "__main__":
    guard()
    t0 = time.perf_counter()
    br = Path(r"<DOT_WORKSPACE>\R71-Branch-G\branch")
    ev_g02 = load("evg02", br / "benchmarks/G02/eval_g02_dev.py")
    obs = load("s3b_m", br / "studies/G02_S3_dense_representation/g02_s3b_observer.py")
    b1 = obs.load_parents(verify_sha=True)["b1"]
    ev_s3b = load("evs3b", br / "studies/G02_S3_dense_representation/eval_g02_s3b.py")
    au = json.loads((br / "studies/G02_S3_dense_representation/dev_patch_pitch_audit.json").read_text(encoding="utf-8"))
    cls_map = {(r["slug"], int(r["track_id"])): r["classification"] for r in au["tracks"]}

    items = []; gts = {}
    mb = json.loads((br / "benchmarks/G02/tier_b_dev/manifest.json").read_text(encoding="utf-8"))
    for h in mb["arrangements"]:
        sl = h["slug"]
        am = json.loads((br / "benchmarks/G02/tier_b_dev/arrangements" / sl / "arrangement_meta.json").read_text(encoding="utf-8"))
        items.append({"key": "TB::"+sl, "suite": "TB", "id": sl, "ap": str(br / "benchmarks/G02/tier_b_dev" / am["audio_relpath"]), "sr": 44100, "sc": 8388608.0, "ck": "441", "dur": float(am["duration_s"])})
        gts["TB::"+sl] = am["notes"]
    ma = json.loads((br / "benchmarks/G02/tier_a_dev/manifest.json").read_text(encoding="utf-8"))
    for r in ma["records"]:
        eid = r["excerpt_id"]
        items.append({"key": "TA::"+eid, "suite": "TA", "id": eid, "tier": r["tier"], "ap": str(br / "benchmarks/G02/tier_a_dev" / r["audio_relpath"]), "sr": 48000, "sc": 1.0, "ck": "48", "dur": float(r["duration_s"])})
        gts["TA::"+eid] = r["notes"]

    nw = 8
    shards = [[] for _ in range(nw)]
    for i, it in enumerate(items): shards[i % nw].append(it)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(sh, q)) for sh in shards]
    for p in ps: p.start()
    evs = {}
    for _ in ps:
        for k, v in q.get(): evs[k] = v
    for p in ps: p.join()

    # Compare vs dev_run_s3b_chained (C1_v2)
    ch = json.loads((br / "studies/G02_S3_dense_representation/dev_run_s3b_chained/g02_s3b_eval_results.json").read_text(encoding="utf-8"))
    c1_tb = {r["slug"]: r for r in ch["stages"]["S3b-3b"]["g02_tb_rows"]}
    print(f"Done in {time.perf_counter()-t0:.1f}s")
    m50s, m100s, offs, frs, snds = [], [], [], [], []
    for it in [x for x in items if x["suite"] == "TB"]:
        gt = gts[it["key"]]; ev = evs[it["key"]]; sl = it["id"]
        m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)["f1"]
        m100 = ev_g02.match_mirex_events(gt, ev, 0.100, False)["f1"]
        off = ev_g02.match_mirex_events(gt, ev, 0.050, True)["f1"]
        g100 = ev_s3b._events_to_grid100(ev, it["dur"])
        fr = float(b1._score_frame_grid_100ms(g100, gt, hop_s=0.10)["frame_f1"])
        snd = ev_s3b._match_snd_event_f1(gt, ev, cls_map, sl, "snd", 0.050, False)["f1"]
        r1 = c1_tb[sl]
        print(f"  {sl[:6]} C0={m50:.4f} (C1={r1['m50_f1']:.4f}, d={m50-r1['m50_f1']:+.4f}) | Off C0={off:.4f} (C1={r1['off50_f1']:.4f}) | Fr C0={fr:.4f} (C1={r1['fr100_f1']:.4f}) | SND C0={snd:.4f} (C1={r1['m50_snd']:.4f}) | n={len(ev)}/{r1['n_pred']}")
        m50s.append(m50); m100s.append(m100); offs.append(off); frs.append(fr); snds.append(snd)
    s1 = ch["stages"]["S3b-3b"]["summary"]
    print(f"  MEAN  C0 M50={np.mean(m50s):.4f} (C1={s1['g02_tb_m50_raw']:.4f}) M100={np.mean(m100s):.4f} (C1={s1['g02_tb_m100_raw']:.4f}) Off50={np.mean(offs):.4f} (C1={s1['g02_tb_off50_raw']:.4f}) Fr100={np.mean(frs):.4f} (C1={s1['g02_tb_fr100_raw']:.4f}) SND={np.mean(snds):.4f} (C1={s1['g02_tb_m50_snd']:.4f})")
    for t in ("M1","M2","M3","M4","M4_DIAG","M5","R0"):
        sub = [x for x in items if x["suite"]=="TA" and x["tier"]==t]
        v = np.mean([ev_g02.match_mirex_events(gts[x["key"]], evs[x["key"]], 0.050, False)["f1"] for x in sub])
        vc = s1["g02_ta_by_tier"][t]["m50"]
        print(f"  TA {t:7s}: C0={v:.4f} (C1={vc:.4f}, d={v-vc:+.4f})")
