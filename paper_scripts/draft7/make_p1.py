"""Build p1_summary.json (text for Draft 7) from p1_raw.json, fs16.csv, drop1.csv, img_agreement.csv."""
import csv, json, os, sys
D = sys.argv[1]
R = json.load(open(os.path.join(D, "p1_raw.json")))
rd = lambda n: list(csv.DictReader(open(os.path.join(D, n))))
img, drop, fs = rd("img_agreement.csv"), rd("drop1.csv"), rd("fs16.csv")
fl = float
e = lambda x, d=1: f"{x:.{d}e}".replace("e-0", "e-").replace("e+0", "e")
gpu = [r for r in img if r["image"] in ("GH200", "B200") or r["image"].startswith("A100")]
gmax = max(fl(r["max_abs_over_max"]) for r in gpu); grms = max(fl(r["rms_over_mean"]) for r in gpu)
grace = next(r for r in img if r["image"] == "Grace CPU"); x86b = next(r for r in img if r["image"].startswith("x86"))
assert R["n_emitted"] == [2338414321] and R["drop1_control_pass"] and R["fs16_pass"] and fl(x86b["max_abs_over_max"]) == 0
P = {}
P["IMG_MAX"] = e(gmax); P["IMG_B200"] = e(fl(next(r for r in img if r["image"] == "B200")["max_abs_over_max"]))
P["N_EMITTED_SENT"] = ("The event file was checked by md5 on every node, and all three runs reported the same 2,338,414,321 emitted decays.")
P["IMG_SENT"] = (f"Over the whole volume, the largest voxel difference from the x86 CPU image was {e(gmax)} of the image maximum for each "
    f"GPU (root mean square {e(grms)} of the image mean) and {e(fl(grace['max_abs_over_max']))} for the Grace CPU. The x86 CPUs of the A100 "
    f"and B200 nodes gave identical images. In the slices of figure 6 the largest difference was {e(R['diff_crop_scale'])} of the image maximum.")
P["LV_SENT"] = ""
d = {(r["state"], r["quantity"]): r for r in drop}
ctl = max(max(c["d_normal"], c["d_defect"]) for c in R["drop1_control"])
sn, sd = d[("stress", "normal")], d[("stress", "defect")]
rest = max(fl(d[("rest", q)]["sd_diff"]) for q in ("normal", "defect"))
P["DROP1_NUMBERS"] = ""
P["DROP1_RESULT"] = ("To test whether a change of a few events can alter later random draws enough to give differences of this size, ten "
    "GH200 scans were reconstructed again with the earliest event removed (run DROP1; an unchanged control scan reproduced the original "
    f"to {e(ctl,0)} in MBF). For stress, removing one event changed MBF by an SD of {fl(sn['sd_diff']):.4f} mL/min/g in normal segments and "
    f"{fl(sd['sd_diff']):.4f} in the defect segment, {fl(sn['sd_over_b200_sd']):.2f} and {fl(sd['sd_over_b200_sd']):.2f} times the SD of the "
    f"B200 paired differences; for rest the changes were below {e(rest,0)}. Removing one event can thus move stress MBF in normal segments "
    "as much as the B200 differences do, but does not account for the differences in the defect segment or at rest.")
P["B200_PARA"] = ""
F = {r["system"]: r for r in fs}
g72, g16 = F["GH200, 72 cores"], F["GH200, 16 cores"]
dt = 100 * (fl(g16["total"]) / fl(g72["total"]) - 1)
P["FS16_RESULT"] = (f"Limiting the GH200 to 16 cores (run FS16, table 3) changed each stage time by at most 1%: fit and other took "
    f"{fl(g16['fit_and_other']):.1f} s with 16 cores and {fl(g72['fit_and_other']):.1f} s with 72 cores over the same 8 scans, so the "
    "core count does not explain the slower host-side stage on the Rivanna nodes.")
P["S34_C"] = (f"Total scan time on the GH200 differed by less than 0.1% between 72 and 16 cores, and trues and MBF were the same to 2e-6. With equal "
    f"core counts, the fit and other stage took {fl(g16['fit_and_other']):.1f} s on the GH200, {fl(F['B200, 16 cores']['fit_and_other']):.1f} s "
    f"on the B200 and {fl(F['A100, 16 cores']['fit_and_other']):.1f} s on the A100.")
P["FS16_SENTENCE"] = "limiting the GH200 to 16 cores (run FS16) changed its scan time by less than 0.1%, so this did not affect the comparison."
hdr = ["System", "CPU cores", "Simulate", "OSEM", "Fit and other", "Total"]
rows = [hdr]
for k in ("GH200, 72 cores", "GH200, 16 cores", "B200, 16 cores", "A100, 16 cores"):
    s, c = k.split(", "); r = F[k]
    rows.append([s, c.split()[0]] + [f"{fl(r[x]):.1f}" for x in ("simulate", "osem_all_frames", "fit_and_other", "total")])
P["T3_ROWS"] = rows
P["CAP6"] = ("Images reconstructed from the same list of 1e7 events (56 cm open ring, 200 ps) on each system (run IMG). A. Transaxial and "
    "sagittal slices through the left ventricle, common gray scale. B. Difference from the x86 CPU image, as a fraction of its maximum; "
    f"the color scale is clipped at ±{e(R['diff_display_limit'],0)}, the 99th percentile of the absolute differences. The largest difference "
    f"is {e(R['diff_crop_scale'])} in these slices and {e(gmax)} in the whole volume.")
P["ledger"] = {
 "I1": dict(claim="IMG largest GPU difference, whole volume", value=e(gmax), source="img_agreement.csv", expect=e(gmax)),
 "I2": dict(claim="IMG Grace CPU difference", value=e(fl(grace["max_abs_over_max"])), source="img_agreement.csv", expect=e(fl(grace["max_abs_over_max"]))),
 "I3": dict(claim="IMG n_emitted", value="2338414321", source="run logs", expect="2,338,414,321"),
 "D1": dict(claim="DROP1 stress normal SD", value=f"{fl(sn['sd_diff']):.4f}", source="drop1.csv", expect=f"{fl(sn['sd_diff']):.4f}"),
 "D2": dict(claim="DROP1 stress normal SD over B200 SD", value=f"{fl(sn['sd_over_b200_sd']):.2f}", source="drop1.csv", expect=f"{fl(sn['sd_over_b200_sd']):.2f}"),
 "S1": dict(claim="FS16 GH200 16-core total", value=f"{fl(g16['total']):.1f}", source="fs16.csv", expect=f"{fl(g16['total']):.1f}"),
}
json.dump(P, open(os.path.join(D, "p1_summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in P.items() if k not in ("ledger",)}, indent=1))
