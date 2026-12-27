"""QC for Draft 7 numbers (paper 1). Recomputes key numbers from the result CSVs and checks
that each formatted value appears in the Draft 7 text. Writes numbers_ledger.csv.

usage: python qc_numbers.py --csv DIR --text d7.txt [--p1 p1_summary.json] [--out numbers_ledger.csv]
d7.txt: pandoc -t plain --wrap=none of the Draft 7 docx.
"""
import argparse, csv, json, os, re

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--text", required=True)
ap.add_argument("--p1", default=None)
ap.add_argument("--out", default="numbers_ledger.csv")
a = ap.parse_args()

T = re.sub(r"\s+", " ", open(a.text, encoding="utf-8").read())
rd = lambda n: list(csv.DictReader(open(os.path.join(a.csv, n))))
paired, gvc, trues = rd("fs_paired.csv"), rd("gpu_vs_cpu.csv"), rd("fs_trues.csv")
f = float
rows = []


def add(id_, claim, value, source, expect):
    """expect: string(s) that must appear in the text (any one of a list)."""
    ex = expect if isinstance(expect, list) else [expect]
    hit = next((e for e in ex if e in T), None)
    rows.append(dict(id=id_, claim=claim, value=value, source=source, text_string=hit or ex[0], in_text="yes" if hit else "NO"))


# fidelity: identical events and same seeds
b = [r for r in paired if r["pair"].startswith("B200") and r["quantity"] in ("normal", "defect") and r["state"] != "MFR"]
lo, hi = min(f(r["sd_ratio"]) for r in b), max(f(r["sd_ratio"]) for r in b)
add("F1", "B200 paired SD ratio range (MBF)", f"{lo:.2f} to {hi:.2f}", "fs_paired.csv", f"{lo:.2f} to {hi:.2f}")
md = [f(r["mean_diff"]) for r in b]
add("F2", "B200 paired mean difference range", f"{min(md):+.3f} to {max(md):+.3f}", "fs_paired.csv",
    [f"{min(md):.3f} to {max(md):+.3f}".replace("-", "−"), f"{min(md):.3f} to +{max(md):.3f}", f"{min(md):.3f} to {max(md):+.3f}"])
ta = next(r for r in trues if r["pair"].startswith("A100"))
add("F3", "A100 vs GH200 identical trues", f"{ta['identical_trues']}/{ta['n_scans']}", "fs_trues.csv", f"{ta['identical_trues']} of {ta['n_scans']}")
add("F4", "A100 vs GH200 largest MBF diff, defect", f"{f(ta['max_abs_defect_identical']):.2g}", "fs_trues.csv",
    [f"{f(ta['max_abs_defect_identical']):.2e}".replace("e-06", "e-6"), "1.2e-6", "1.17e-6"])
tb = next(r for r in trues if r["pair"].startswith("B200"))
add("F5", "B200 vs GH200 identical trues", f"{tb['identical_trues']}/{tb['n_scans']}", "fs_trues.csv", f"{tb['identical_trues']} of {tb['n_scans']}")
add("F6", "B200 largest trues difference", tb["largest_trues_diff"], "fs_trues.csv", f"up to {tb['largest_trues_diff']} events")

# GPU against CPU
pct = [f(r["diff_pct"]) for r in gvc]
add("C1", "GPU minus CPU, percent range", f"{min(pct):.1f}% to {max(pct):+.1f}%", "gpu_vs_cpu.csv",
    [f"{min(pct):.1f}% to {max(pct):+.1f}%".replace("-", "−"), f"{min(pct):.1f}% to +{max(pct):.1f}%", f"{min(pct):.1f}% to {max(pct):.1f}%"])
ex = [r for r in gvc if f(r["ci_low"]) > 0 or f(r["ci_high"]) < 0]
add("C2", "CIs excluding zero", f"{len(ex)} of {len(gvc)}", "gpu_vs_cpu.csv", [f"{len(ex)} of {len(gvc)}", f"One of the {len(gvc)}", f"one of the {len(gvc)}"])
for r in ex:
    add("C3", f"CI excluding zero: {r['ring']} {r['ctr_ps']} {r['state']} {r['quantity']}", f"{f(r['diff']):+.3f}", "gpu_vs_cpu.csv",
        [f"+{f(r['diff']):.3f}", f"{f(r['diff']):.3f}"])

# p1 runs (when available)
if a.p1 and os.path.exists(a.p1):
    P = json.load(open(a.p1))
    for k, v in P.get("ledger", {}).items():
        add(k, v["claim"], v["value"], v["source"], v["expect"])

# placeholders and style
for ph in re.findall(r"\{[A-Z0-9_]+\}|\[[A-Z0-9_]{4,}\]", T):
    rows.append(dict(id="PH", claim="unfilled placeholder", value=ph, source="text", text_string=ph, in_text="NO"))
for bad in ["—", " – ", "colour", "analyse", "centre", "modelling", "behaviour"]:
    n = T.count(bad)
    if n:
        rows.append(dict(id="STY", claim=f"style: {bad!r}", value=str(n), source="text", text_string=bad, in_text="NO"))

with open(a.out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
bad = [r for r in rows if r["in_text"] != "yes"]
print(f"{len(rows)} checks, {len(bad)} failing")
for r in bad:
    print(" ", r["id"], r["claim"], r["value"])
