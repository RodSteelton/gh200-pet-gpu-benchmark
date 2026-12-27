"""Paper 1, Draft 7, task T2: fidelity analysis from existing result files (no cluster runs needed).

Usage: python fidelity_analysis.py --root <Claude-analysis folder> --out <output folder>
Writes fs_paired.csv, fs_trues.csv, fixed_list_metrics.csv, gpu_vs_cpu.csv, Fig_mbf_agreement.{png,svg,pdf}.
numpy, scipy and matplotlib only.
"""
import argparse, csv, glob, json, os
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SYS = {"GH200": "FS", "A100": "FS_a100", "B200": "FS_b200"}
CFGS, STATES, CTRS = ["R280_slot", "R350_closed"], ["rest", "stress"], [200, 320]
C = {"GH200": "#0072B2", "A100": "#E69F00", "B200": "#009E73", "CPU": "#555555"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "figure.dpi": 100})


def load_fs(root):
    """{system: {(cfg, ctr, state, real): record}}"""
    out = {}
    for s, d in SYS.items():
        out[s] = {}
        for ctr in CTRS:
            for f in glob.glob(os.path.join(root, "neo_bench", "results", d, f"dynamic_gpu_c{ctr}", "gpu_*.json")):
                r = json.load(open(f))
                if abs(r.get("scale", 1.0) - 1.0) > 1e-12:
                    continue
                out[s][(r["config"], ctr, r["state"], r["real"])] = r
    return out


def add_mfr(D):
    """MFR per scan: stress over rest for the same ring, CTR and scan number."""
    for s in D:
        for (cfg, ctr, st, real), r in list(D[s].items()):
            if st != "stress":
                continue
            q = D[s].get((cfg, ctr, "rest", real))
            if q is None:
                continue
            r["mfr_normal"] = r["mbf_normal_mean"] / q["mbf_normal_mean"]
            r["mfr_defect"] = r["mbf_defect"] / q["mbf_defect"]


QTY = [("normal", "mbf_normal_mean"), ("defect", "mbf_defect")]


def paired(D, other, ref="GH200"):
    rows = []
    for cfg in CFGS:
        for ctr in CTRS:
            for st in STATES + ["mfr"]:
                for qn, key in QTY:
                    k_state = "stress" if st == "mfr" else st
                    k = ("mfr_" + qn) if st == "mfr" else key
                    keys = sorted(x for x in D[ref] if x[0] == cfg and x[1] == ctr and x[2] == k_state
                                  and x in D[other] and k in D[ref][x] and k in D[other][x])
                    a = np.array([D[ref][x][k] for x in keys]); b = np.array([D[other][x][k] for x in keys])
                    d = b - a
                    sd_ref = a.std(ddof=1)
                    m, s = d.mean(), d.std(ddof=1)
                    rows.append(dict(pair=f"{other} minus {ref}", ring=cfg, ctr_ps=ctr,
                                     state="MFR" if st == "mfr" else st, quantity=qn, n=len(d),
                                     mean_diff=m, sd_diff=s, loa_low=m - 1.96 * s, loa_high=m + 1.96 * s,
                                     sd_ref_scan_to_scan=sd_ref, sd_ratio=s / sd_ref, max_abs_diff=np.abs(d).max()))
    return rows


def trues(D, other, ref="GH200"):
    keys = sorted(set(D[ref]) & set(D[other]))
    same = [x for x in keys if D[ref][x]["n_trues"] == D[other][x]["n_trues"]]
    diff = [x for x in keys if x not in same]
    def mx(ks, key):
        return max([abs(D[other][x][key] - D[ref][x][key]) for x in ks], default=float("nan"))
    return dict(pair=f"{other} minus {ref}", n_scans=len(keys), identical_trues=len(same),
                largest_trues_diff=max(abs(D[other][x]["n_trues"] - D[ref][x]["n_trues"]) for x in keys),
                max_abs_normal_identical=mx(same, "mbf_normal_mean"), max_abs_defect_identical=mx(same, "mbf_defect"),
                max_abs_normal_different=mx(diff, "mbf_normal_mean"), max_abs_defect_different=mx(diff, "mbf_defect"),
                gpu_ref=sorted({D[ref][x]["gpu"] for x in keys}), gpu_other=sorted({D[other][x]["gpu"] for x in keys}))


def device_label(env, dev):
    g, m, cpu = env.get("gpu", "") or "", env.get("machine", ""), env.get("cpu_model", "") or ""
    if dev == "cpu":
        return "Grace CPU" if m == "aarch64" else f"x86 CPU ({cpu.replace('AMD ', '').replace(' Processor', '')})"
    for k in ("GH200", "B200"):
        if k in g:
            return k
    if "A100" in g:
        return "A100-80GB" if "80" in g else "A100-40GB"
    return g


def fixed_list(root):
    rows = []
    files = glob.glob(os.path.join(root, "neo_bench", "results", "bench_B_*.json")) + \
        glob.glob(os.path.join(root, "neo_bench", "results", "rivanna", "bench_B_*.json"))
    for f in sorted(files):
        d = json.load(open(f))
        for ctr, row in d["ctr"].items():
            gfast = row.get("gpu", {}).get("fast") if "gpu" in row else None
            for dev in ("cpu", "gpu"):
                if dev not in row or not row[dev].get("lv"):
                    continue
                fast = row[dev].get("fast", gfast)
                rows.append(dict(file=os.path.basename(f), n_emitted=d["inputs"].get("n_emitted"), n_events=d["n_events"],
                                 replicate=d.get("replicate", 1), ctr_ps=int(ctr),
                                 fast="unknown" if fast is None else bool(fast),
                                 device=device_label(d["env"], dev), **row[dev]["lv"]))
    groups = {}
    for r in rows:
        groups.setdefault((r["n_emitted"], r["n_events"], r["ctr_ps"], r["fast"]), []).append(r)
    out = []
    for k, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        sp = {m: max(r[m] for r in rs) - min(r[m] for r in rs) for m in ("myo_recovery", "segment_cv_pct", "ant_inf_over_sep_lat")}
        for r in rs:
            out.append(dict(r, group=f"n_emitted={k[0]} n={k[1]} ctr={k[2]} fast={k[3]}", n_in_group=len(rs),
                            devices_in_group=";".join(sorted({x['device'] for x in rs})),
                            spread_myo_recovery=sp["myo_recovery"], spread_segment_cv_pct=sp["segment_cv_pct"],
                            spread_ant_inf_over_sep_lat=sp["ant_inf_over_sep_lat"]))
    return out


def load_cpu(root):
    """{(cfg, ctr, state, real): dict(normal, defect)} from the original CPU task files."""
    out = {}
    for ctr, sub in ((200, ""), (320, "dynamic_320")):
        for cfg in CFGS:
            for st in STATES:
                for real in range(5):
                    f = os.path.join(root, "results", "exercise_pet_recon", sub, f"task_{cfg}_{st}_r{real}.json")
                    if not os.path.exists(f):
                        continue
                    d = json.load(open(f))
                    if d["meta"].get("ctr_ps") != ctr:
                        raise SystemExit(f"{f}: ctr_ps {d['meta'].get('ctr_ps')} != {ctr}")
                    nm = [r["mbf"] for r in d["rows"] if not r["defect"]]
                    df = [r["mbf"] for r in d["rows"] if r["defect"]]
                    assert len(df) == 1 and len(nm) == 15, f
                    out[(cfg, ctr, st, real)] = dict(mbf_normal_mean=float(np.mean(nm)), mbf_defect=float(df[0]),
                                                     n_trues=d["meta"]["n_trues"])
    return out


def gpu_vs_cpu(G, Cp):
    rows = []
    for cfg in CFGS:
        for ctr in CTRS:
            for st in STATES + ["MFR"]:
                for qn, key in QTY:
                    if st == "MFR":
                        g = [G[x]["mfr_" + qn] for x in G if x[:3] == (cfg, ctr, "stress") and "mfr_" + qn in G[x]]
                        c = [Cp[(cfg, ctr, "stress", r)][key] / Cp[(cfg, ctr, "rest", r)][key] for r in range(5)
                             if (cfg, ctr, "stress", r) in Cp and (cfg, ctr, "rest", r) in Cp]
                    else:
                        g = [G[x][key] for x in G if x[:3] == (cfg, ctr, st)]
                        c = [Cp[x][key] for x in Cp if x[:3] == (cfg, ctr, st)]
                    if not g or not c:
                        continue
                    g, c = np.array(g), np.array(c)
                    d = g.mean() - c.mean()
                    vg, vc = g.var(ddof=1) / len(g), c.var(ddof=1) / len(c)
                    se = np.sqrt(vg + vc)
                    dof = (vg + vc) ** 2 / (vg ** 2 / (len(g) - 1) + vc ** 2 / (len(c) - 1))
                    t = stats.t.ppf(0.975, dof)
                    rows.append(dict(ring=cfg, ctr_ps=ctr, state=st, quantity=qn, n_gpu=len(g), n_cpu=len(c),
                                     gpu_mean=g.mean(), gpu_sd=g.std(ddof=1), cpu_mean=c.mean(), cpu_sd=c.std(ddof=1),
                                     diff=d, ci_low=d - t * se, ci_high=d + t * se, welch_dof=dof,
                                     diff_pct=100 * d / c.mean(), ci_low_pct=100 * (d - t * se) / c.mean(),
                                     ci_high_pct=100 * (d + t * se) / c.mean()))
    return rows


def write(path, rows):
    keys = list(rows[0].keys())
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})


def figure(D, Cp, out):
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 6.0))
    for j, (qn, key, truth, ttl) in enumerate([("normal", "mbf_normal_mean", 3.0, "Normal segments"),
                                                ("defect", "mbf_defect", 1.5, "Defect segment")]):
        ax = axs[0, j]
        names = ["CPU", "GH200", "A100", "B200"]
        for i, k in enumerate(names):
            if k == "CPU":
                y = np.array([Cp[x][key] for x in Cp if x[:3] == ("R280_slot", 200, "stress")])
            else:
                y = np.array([D[k][x][key] for x in D[k] if x[:3] == ("R280_slot", 200, "stress")])
            xx = i + (np.random.RandomState(1).rand(len(y)) - .5) * .25
            ax.scatter(xx, y, s=9, color=C[k], alpha=.7, lw=0)
            ax.errorbar(i, y.mean(), y.std(ddof=1), color="k", capsize=3, lw=1, zorder=3, marker="_", ms=10)
        ax.axhline(truth, color="#333", ls="--", lw=1); ax.text(3.45, truth, " truth", va="bottom", ha="right", fontsize=7)
        ax.set_xticks(range(4)); ax.set_xticklabels(["CPU\n(n = 5)", "GH200\n(n = 20)", "A100\n(n = 20)", "B200\n(n = 20)"])
        ax.set_title(f"Stress MBF, {ttl.lower()}", fontsize=9, loc="left"); ax.grid(axis="x", visible=False)
        if j == 0:
            ax.set_ylabel("MBF (mL/min/g)")
        ax = axs[1, j]
        for k in ("B200", "A100"):
            keys = sorted(x for x in D["GH200"] if x[:3] == ("R280_slot", 200, "stress") and x in D[k])
            a = np.array([D["GH200"][x][key] for x in keys]); b = np.array([D[k][x][key] for x in keys])
            d, m = b - a, (a + b) / 2
            ax.scatter(m, d, s=14, color=C[k], alpha=.85, lw=0, label=f"{k} minus GH200", marker="o" if k == "B200" else "s")
            mu, sd = d.mean(), d.std(ddof=1)
            if k == "B200":
                for v, ls in ((mu, "-"), (mu - 1.96 * sd, "--"), (mu + 1.96 * sd, "--")):
                    ax.axhline(v, color=C[k], ls=ls, lw=1)
                ax.text(1.0, mu + 1.96 * sd, f"+1.96 SD {mu + 1.96 * sd:+.3f}", transform=ax.get_yaxis_transform(),
                        ha="right", va="bottom", fontsize=7, color=C[k])
                ax.text(1.0, mu - 1.96 * sd, f"-1.96 SD {mu - 1.96 * sd:+.3f}", transform=ax.get_yaxis_transform(),
                        ha="right", va="top", fontsize=7, color=C[k])
        ax.axhline(0, color="#333", lw=.8)
        ax.set_xlabel("Mean of the pair, MBF (mL/min/g)")
        if j == 0:
            ax.set_ylabel("Difference, MBF (mL/min/g)")
        ax.set_title(f"Paired differences, {ttl.lower()}", fontsize=9, loc="left")
        if j == 1:
            ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.text(0.0, 0.985, "A.", fontsize=11, fontweight="bold", ha="left", va="top")
    fig.text(0.0, 0.49, "B.", fontsize=11, fontweight="bold", ha="left", va="top")
    fig.tight_layout(rect=(0.02, 0, 1, 1), h_pad=2.0)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(out, f"Fig_mbf_agreement.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = load_fs(a.root)
    print({s: len(v) for s, v in D.items()})
    add_mfr(D)
    write(os.path.join(a.out, "fs_paired.csv"), paired(D, "A100") + paired(D, "B200"))
    tr = [trues(D, "A100"), trues(D, "B200")]
    write(os.path.join(a.out, "fs_trues.csv"), tr)
    for t in tr:
        print(t)
    write(os.path.join(a.out, "fixed_list_metrics.csv"), fixed_list(a.root))
    Cp = load_cpu(a.root)
    print("CPU scans", len(Cp))
    write(os.path.join(a.out, "gpu_vs_cpu.csv"), gpu_vs_cpu(D["GH200"], Cp))
    figure(D, Cp, a.out)


if __name__ == "__main__":
    main()
