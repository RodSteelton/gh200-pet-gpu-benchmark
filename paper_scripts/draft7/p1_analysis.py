"""Paper 1, Draft 7, task T4: analysis of runs IMG, DROP1 and FS16.

Usage: python p1_analysis.py --root <Claude-analysis folder> --out <output folder>
Reads neo_bench/results/p1 (NEO tgz files) and neo_bench/results/rivanna/p1 (Rivanna tgz files), extracts them into
<out>/p1_extract, and writes img_agreement.csv, drop1.csv, fs16.csv, Fig_images.{png,svg,pdf} and p1_summary.json.
"""
import argparse, csv, glob, json, os, tarfile
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9})
RING = {"R280_slot": "56 cm open", "R350_closed": "70 cm closed"}


def extract(tgzs, dest):
    os.makedirs(dest, exist_ok=True)
    for t in tgzs:
        with tarfile.open(t) as tf:
            for m in tf.getmembers():
                if m.isfile() and not m.name.startswith("/") and ".." not in m.name:
                    tf.extract(m, dest, filter="data")
    return dest


def latest(paths):
    return sorted(paths, key=os.path.getmtime)[-1] if paths else None


def run_img(root, out, S):
    sysdirs = {}
    for tag, pat in (("neo", "neo_bench/results/p1/runP1img_files_*.tgz"),
                     ("a100", "neo_bench/results/rivanna/p1/rivIMG_a100_files_*.tgz"),
                     ("b200", "neo_bench/results/rivanna/p1/rivIMG_b200_files_*.tgz")):
        t = latest(glob.glob(os.path.join(root, pat)))
        if not t:
            print("missing", pat); return None
        sysdirs[tag] = extract([t], os.path.join(out, "p1_extract", "img_" + tag))
    imgs, meta = {}, {}
    for tag, d in sysdirs.items():
        js = json.load(open(latest(glob.glob(os.path.join(d, "bench", "bench_B_*.json")))))
        mach = js["env"]["machine"]
        g = js["env"].get("gpu", "")
        gname = "GH200" if "GH200" in g else ("A100-80GB" if "80GB" in g else "A100-40GB") if "A100" in g else "B200" if "B200" in g else g
        cname = "Grace CPU" if mach == "aarch64" else f"x86 CPU ({tag.upper()} node)"
        imgs[cname] = np.load(os.path.join(d, "bench", f"bench_img_R280_slot_P90_ctr200_cpu_{mach}.npy")).astype(np.float64)
        imgs[gname] = np.load(os.path.join(d, "bench", f"bench_img_R280_slot_P90_ctr200_gpu_{mach}.npy")).astype(np.float64)
        row = js["ctr"]["200"]
        meta[tag] = dict(n_emitted=js["inputs"]["n_emitted"], gpu=g, cpu_model=js["env"].get("cpu_model"), threads=js["env"]["numba_threads"],
                         lv={cname: row["cpu"]["lv"], gname: row["gpu"]["lv"]}, agreement=row.get("agreement"),
                         t_cpu=row["cpu"]["median_s"], t_gpu=row["gpu"]["median_s"])
    ref_name = "x86 CPU (A100 node)"
    ref = imgs[ref_name]; m = ref > 0
    rows = []
    for k, im in imgs.items():
        if k == ref_name: continue
        d = im - ref
        rows.append(dict(image=k, reference=ref_name, max_abs_over_max=float(np.abs(d).max() / ref.max()),
                         rms_over_mean=float(np.sqrt(np.mean(d[m] ** 2)) / ref[m].mean())))
    with open(os.path.join(out, "img_agreement.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    lvs = {}
    for tag in meta:
        lvs.update(meta[tag]["lv"])
    S["img_rows"], S["img_meta"], S["lv"] = rows, meta, lvs
    S["IMG_MAX_NUM"] = max(r["max_abs_over_max"] for r in rows)
    S["IMG_RMS_NUM"] = max(r["rms_over_mean"] for r in rows)
    S["IMG_B200_NUM"] = [r for r in rows if r["image"] == "B200"][0]["max_abs_over_max"]
    S["n_emitted"] = sorted({v["n_emitted"] for v in meta.values()})
    # ---- figure
    from scipy.ndimage import uniform_filter
    sm = uniform_filter(ref, 5); sm[:15] = 0; sm[-15:] = 0
    z, y, x = np.unravel_index(sm.argmax(), sm.shape)
    S["slice"] = dict(z=int(z), y=int(y), x=int(x))
    order = [ref_name, "Grace CPU", [k for k in imgs if k.startswith("A100")][0], "B200", "GH200"]
    labels = {ref_name: "x86 CPU", "Grace CPU": "Grace CPU"}
    vmax = np.percentile(ref[m], 99.9)
    dmax = max(np.abs(imgs[k] - ref).max() for k in order[1:])
    S["diff_scale"] = float(dmax / ref.max())
    ys, xs = slice(max(0, y - 45), y + 45), slice(max(0, x - 60), x + 30)
    rm = ref.max()
    crop = lambda a: np.concatenate([a[z, ys, xs].ravel(), a[:, ys, x].ravel()])
    dcrop = max(np.abs(crop(imgs[k] - ref)).max() for k in order[1:]) / rm
    d99 = max(np.percentile(np.abs(crop(imgs[k] - ref)), 99) for k in order[1:]) / rm
    dlim = float(f"{d99:.0e}") if d99 > 0 else dcrop
    S["diff_display_limit"] = dlim
    S["diff_crop_scale"] = float(dcrop)
    fig, axs = plt.subplots(4, 5, figsize=(7.2, 6.4), gridspec_kw=dict(height_ratios=[90, 80, 90, 80]))
    for c, k in enumerate(order):
        im = imgs[k]
        tr, sg = im[z, ys, xs], im[::-1, ys, x]
        d = (im - ref) / rm
        dtr, dsg = d[z, ys, xs], d[::-1, ys, x]
        axs[0, c].imshow(tr, cmap="gray", vmin=0, vmax=vmax)
        axs[1, c].imshow(sg, cmap="gray", vmin=0, vmax=vmax, aspect=1)
        axs[0, c].set_title(labels.get(k, k), fontsize=9)
        if c == 0:
            for r in (2, 3): axs[r, c].axis("off")
            pass
        else:
            hd = axs[2, c].imshow(dtr, cmap="RdBu_r", vmin=-dlim, vmax=dlim)
            axs[3, c].imshow(dsg, cmap="RdBu_r", vmin=-dlim, vmax=dlim, aspect=1)
        for r in range(4): axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
    axs[0, 0].set_ylabel("transaxial"); axs[1, 0].set_ylabel("sagittal")
    for r, lab in ((2, "transaxial"), (3, "sagittal")):
        axs[r, 0].text(0.97, 0.5, lab, rotation=90, ha="right", va="center", fontsize=10, transform=axs[r, 0].transAxes)
    fig.text(0.0, 0.99, "A.", fontsize=11, fontweight="bold", va="top")
    fig.text(0.0, 0.50, "B.", fontsize=11, fontweight="bold", va="top")
    fig.tight_layout(rect=(0.02, 0, 0.93, 1), h_pad=0.3, w_pad=0.2)
    cax = fig.add_axes([0.945, 0.06, 0.015, 0.36])
    cb = fig.colorbar(hd, cax=cax, extend="both")
    tk = [-dlim, -dlim / 2, 0, dlim / 2, dlim]
    cb.set_ticks(tk); cb.set_ticklabels([("0" if t == 0 else f"{t:.1e}".replace("e-0", "e-")) for t in tk]); cb.ax.tick_params(labelsize=7)
    cb.set_label("difference from x86 CPU image\n(fraction of image maximum)", fontsize=7)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(out, f"Fig_images.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def load_dir(d, ctrs=("c200",)):
    o = {}
    for f in glob.glob(os.path.join(d, "*.json")):
        r = json.load(open(f))
        if abs(r.get("scale", 1) - 1) < 1e-12:
            o[(r["config"], r["state"], r["real"])] = r
    return o


def run_drop1(root, out, S):
    t = latest(glob.glob(os.path.join(root, "neo_bench/results/p1/runP1drop1_json_*.tgz")))
    if not t: print("missing DROP1"); return None
    d = extract([t], os.path.join(out, "p1_extract", "drop1"))
    ctl, dr = load_dir(os.path.join(d, "dynamic_gpu_c200_ctl")), load_dir(os.path.join(d, "dynamic_gpu_c200_drop1"))
    fs = load_dir(os.path.join(root, "neo_bench/results/FS/dynamic_gpu_c200"))
    cchk = []
    for k, r in ctl.items():
        o = fs[k]
        cchk.append(dict(scan=k, trues_equal=r["n_trues"] == o["n_trues"], d_normal=abs(r["mbf_normal_mean"] - o["mbf_normal_mean"]),
                         d_defect=abs(r["mbf_defect"] - o["mbf_defect"]), dropped=r.get("dropped")))
    S["drop1_control"] = cchk
    S["drop1_control_pass"] = bool(cchk) and all(c["trues_equal"] and c["d_normal"] <= 2e-6 and c["d_defect"] <= 2e-6 for c in cchk)
    paired = {r["ring"] + r["ctr_ps"] + r["state"] + r["quantity"]: r for r in csv.DictReader(open(os.path.join(out, "fs_paired.csv"))) if r["pair"].startswith("B200")}
    rows = []
    for st in ("rest", "stress"):
        for q, key in (("normal", "mbf_normal_mean"), ("defect", "mbf_defect")):
            ks = sorted(k for k in dr if k[0] == "R280_slot" and k[1] == st and k in fs)
            dd = np.array([dr[k][key] - fs[k][key] for k in ks])
            ntd = [fs[k]["n_trues"] - dr[k]["n_trues"] for k in ks]
            sd_ref = np.std([fs[k][key] for k in fs if k[0] == "R280_slot" and k[1] == st], ddof=1)
            b = paired["R280_slot200" + st + q]
            rows.append(dict(state=st, quantity=q, n=len(dd), trues_removed=sorted(set(ntd)), mean_diff=float(dd.mean()), sd_diff=float(dd.std(ddof=1)),
                             max_abs_diff=float(np.abs(dd).max()), sd_ratio_to_gh200_sd=float(dd.std(ddof=1) / sd_ref),
                             b200_sd_diff=float(b["sd_diff"]), b200_max_abs=float(b["max_abs_diff"]),
                             sd_over_b200_sd=float(dd.std(ddof=1) / float(b["sd_diff"]))))
    with open(os.path.join(out, "drop1.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    S["drop1"] = rows
    S["drop1_supported"] = S["drop1_control_pass"] and all(0.5 <= r["sd_over_b200_sd"] <= 2.0 and r["sd_diff"] > 1e-4 for r in rows)
    return True


def run_fs16(root, out, S):
    t = latest(glob.glob(os.path.join(root, "neo_bench/results/p1/runP1fs16_json_*.tgz")))
    if not t: print("missing FS16"); return None
    d = extract([t], os.path.join(out, "p1_extract", "fs16"))
    c16 = load_dir(os.path.join(d, "dynamic_gpu_c200_16c"))
    sets = {"GH200, 72 cores": "FS", "A100, 16 cores": "FS_a100", "B200, 16 cores": "FS_b200"}
    base = {k: load_dir(os.path.join(root, "neo_bench/results", v, "dynamic_gpu_c200")) for k, v in sets.items()}
    keys = sorted(k for k in c16 if k[2] in (0, 1))
    chk = [dict(scan=k, trues_equal=c16[k]["n_trues"] == base["GH200, 72 cores"][k]["n_trues"],
                d_normal=abs(c16[k]["mbf_normal_mean"] - base["GH200, 72 cores"][k]["mbf_normal_mean"]),
                d_defect=abs(c16[k]["mbf_defect"] - base["GH200, 72 cores"][k]["mbf_defect"])) for k in keys]
    S["fs16_check"] = chk
    S["fs16_pass"] = len(keys) == 8 and all(c["trues_equal"] and c["d_normal"] <= 2e-6 and c["d_defect"] <= 2e-6 for c in chk)
    stages = ("simulate", "osem_all_frames", "fit_and_other", "total")
    rows = []
    for name, src in (("GH200, 72 cores", base["GH200, 72 cores"]), ("GH200, 16 cores", c16), ("A100, 16 cores", base["A100, 16 cores"]), ("B200, 16 cores", base["B200, 16 cores"])):
        rows.append(dict(system=name, n=len(keys), **{s: float(np.mean([src[k]["seconds"][s] for k in keys])) for s in stages}))
    with open(os.path.join(out, "fs16.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    S["fs16"] = rows
    return True


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = {}
    for fn in (run_img, run_drop1, run_fs16):
        try:
            S[fn.__name__] = fn(a.root, a.out, S)
        except Exception as e:
            S[fn.__name__] = f"ERROR {e!r}"; print(fn.__name__, "ERROR", repr(e))
    json.dump(S, open(os.path.join(a.out, "p1_raw.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in S.items() if k not in ("img_rows",)}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
