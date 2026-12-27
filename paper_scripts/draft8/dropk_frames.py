"""Paper 1, run DROP: which frames change when events are removed, and statistics of the B200 trues differences.
Usage: python dropk_frames.py <results dir> <dir with the two runP1dropk archives unpacked>"""
import json, sys, math
from pathlib import Path
import numpy as np
R = Path(sys.argv[1]); X = Path(sys.argv[2]); C = "R280_slot"
exact = spill = unexplained = 0; longest = 0; tot = 0; minrel = []
for folder, n in (("dynamic_gpu_c200_drop4", 20), ("dynamic_gpu_c200_dropr1", 10)):
    for st in ("rest", "stress"):
        for r in range(n):
            a = json.load(open(X / folder / f"gpu_{C}_{st}_r{r}.json"))
            za = np.load(X / folder / f"gpu_{C}_{st}_r{r}.npz"); zg = np.load(X / "dynamic_gpu_c200" / f"gpu_{C}_{st}_r{r}.npz")
            rel = np.abs(za["segs"] - zg["segs"]).max(axis=0) / (np.abs(zg["segs"]).max(axis=0) + 1e-30)
            ch = set(np.nonzero(rel > 1e-5)[0].tolist()); dr = set(a["dropped_random"]["frame"]); tot += 1
            assert dr <= ch, (folder, st, r)
            minrel.append(min(rel[f] for f in dr))
            extra = sorted(ch - dr); ok = True; run = 0
            for f in extra:                       # every extra frame must follow a changed frame directly
                if (f - 1) not in ch: ok = False
            for d in sorted(dr):                  # length of the run of extra frames after each removed-event frame
                k = 0
                while (d + k + 1) in ch and (d + k + 1) not in dr: k += 1
                longest = max(longest, k)
            if not extra: exact += 1
            elif ok: spill += 1
            else: unexplained += 1
print(f"scans {tot}: only the frames with a removed event changed in {exact}; also following frames in {spill}; unexplained {unexplained}; longest run of following frames {longest}")
print(f"smallest relative change of a frame image value in a frame with a removed event: {min(minrel):.1e}")
# B200 trues statistics over the 120 scans
d = []; same = 0; eq = 0; small = []
for ctr, n in ((200, 20), (320, 10)):
    for c in ("R280_slot", "R350_closed"):
        for st in ("rest", "stress"):
            for r in range(n):
                g = json.load(open(R / "FS" / f"dynamic_gpu_c{ctr}" / f"gpu_{c}_{st}_r{r}.json")); b = json.load(open(R / "FS_b200" / f"dynamic_gpu_c{ctr}" / f"gpu_{c}_{st}_r{r}.json"))
                dt = b["n_trues"] - g["n_trues"]; m = max(abs(b["mbf_normal_mean"] - g["mbf_normal_mean"]), abs(b["mbf_defect"] - g["mbf_defect"]))
                d.append(dt)
                if dt == 0:
                    eq += 1
                    if m < 1e-5: same += 1; print("  identical MBF:", c, ctr, st, r, f"{m:.1e}")
                    else: small.append(m)
d = np.array(d); mean, var = d.mean(), d.var(ddof=1)
mu1, mu2 = (var + mean) / 2, (var - mean) / 2       # Skellam: gains and losses independent Poisson
def i0(x): return sum((x / 2) ** (2 * k) / math.factorial(k) ** 2 for k in range(60))
p_eq = math.exp(-(mu1 + mu2)) * i0(2 * math.sqrt(mu1 * mu2)); p_none = math.exp(-(mu1 + mu2))
print(f"trues difference B200 minus GH200: mean {mean:.2f}, variance {var:.2f}; events gained {mu1:.2f}, lost {mu2:.2f} per scan")
print(f"expected scans with equal counts {120 * p_eq:.1f} (observed {eq}); expected with no changed event {120 * p_none:.1f} (observed {same}); smallest difference among the other equal-count scans {min(small):.1e}")
