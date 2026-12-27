"""Paper 1, run DROPK: GH200 scans repeated with events removed at random times, compared with the original
GH200 scans (run FS) and with the B200 minus GH200 differences. Usage: python dropk_analysis.py <results dir> <dir with the two runP1dropk archives unpacked>
Writes dropk.csv into the current folder."""
import json, sys, csv
from pathlib import Path
import numpy as np
R = Path(sys.argv[1]); X = Path(sys.argv[2])
C = "R280_slot"
def J(p): return json.load(open(p))
def orig(d, st, r): return J(R / d / "dynamic_gpu_c200" / f"gpu_{C}_{st}_r{r}.json")
out = []
# control
for st in ("rest", "stress"):
    a = J(X / "dynamic_gpu_c200_ctl2" / f"gpu_{C}_{st}_r0.json"); g = orig("FS", st, 0)
    print("control", st, a["n_trues"] - g["n_trues"], a["mbf_normal_mean"] - g["mbf_normal_mean"], a["mbf_defect"] - g["mbf_defect"])
gsd = {}
for st in ("rest", "stress"):
    G = [orig("FS", st, r) for r in range(20)]
    gsd[st] = (np.std([x["mbf_normal_mean"] for x in G], ddof=1), np.std([x["mbf_defect"] for x in G], ddof=1))
def stats(name, folder, n, k):
    for st in ("rest", "stress"):
        dn, dd, db_n, db_d, nfr = [], [], [], [], []
        for r in range(n):
            a = J(X / folder / f"gpu_{C}_{st}_r{r}.json"); g = orig("FS", st, r); b = orig("FS_b200", st, r)
            assert a["n_trues"] == g["n_trues"] - len(a["dropped_random"]["index"]) and len(a["dropped_random"]["index"]) == k
            dn.append(a["mbf_normal_mean"] - g["mbf_normal_mean"]); dd.append(a["mbf_defect"] - g["mbf_defect"])
            db_n.append(b["mbf_normal_mean"] - g["mbf_normal_mean"]); db_d.append(b["mbf_defect"] - g["mbf_defect"])
            nfr.append(len(set(a["dropped_random"]["frame"])))
        for q, d, db, gs in (("normal", dn, db_n, gsd[st][0]), ("defect", dd, db_d, gsd[st][1])):
            d = np.array(d); db = np.array(db)
            row = dict(run=name, events_removed=k, state=st, quantity=q, n=n, mean_diff=d.mean(), sd_diff=d.std(ddof=1),
                       max_abs_diff=np.abs(d).max(), min_abs_diff=np.abs(d).min(), gh200_scan_sd=gs, sd_over_scan_sd=d.std(ddof=1) / gs,
                       b200_sd_diff_same_scans=db.std(ddof=1), b200_max_abs_same_scans=np.abs(db).max(),
                       sd_over_b200_sd=d.std(ddof=1) / db.std(ddof=1), mean_frames_touched=float(np.mean(nfr)))
            out.append(row)
stats("DROP4", "dynamic_gpu_c200_drop4", 20, 4)
stats("DROPR1", "dynamic_gpu_c200_dropr1", 10, 1)
with open("dropk.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for r in out:
    print(f"{r['run']:7s} {r['state']:6s} {r['quantity']:6s} n={r['n']:2d} mean {r['mean_diff']:+.4f} sd {r['sd_diff']:.4f} max {r['max_abs_diff']:.4f} min {r['min_abs_diff']:.1e} "
          f"| /scanSD {r['sd_over_scan_sd']:.2f} | B200 sd {r['b200_sd_diff_same_scans']:.4f} max {r['b200_max_abs_same_scans']:.4f} ratio {r['sd_over_b200_sd']:.2f} | frames {r['mean_frames_touched']:.1f}")
# frame level: which frames changed
print("frame-level check: frames whose blood value changed by more than 1e-5 relative, against frames with a removed event")
agree = tot = 0; spill = []
for folder, n in (("dynamic_gpu_c200_drop4", 20), ("dynamic_gpu_c200_dropr1", 10)):
    for st in ("rest", "stress"):
        for r in range(n):
            a = J(X / folder / f"gpu_{C}_{st}_r{r}.json")
            za = np.load(X / folder / f"gpu_{C}_{st}_r{r}.npz"); zg = np.load(X / "dynamic_gpu_c200" / f"gpu_{C}_{st}_r{r}.npz")
            rel = np.abs(za["segs"] - zg["segs"]).max(axis=0) / (np.abs(zg["segs"]).max(axis=0) + 1e-30)
            ch = set(np.nonzero(rel > 1e-5)[0].tolist()); dr = set(a["dropped_random"]["frame"])
            tot += 1; agree += (ch == dr)
            if ch != dr: spill.append((folder[-6:], st, r, sorted(dr), sorted(ch)))
print(f"changed frames equal the frames with a removed event in {agree} of {tot} scans")
for s in spill[:20]: print("  ", s)
