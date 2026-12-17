"""Run from the project root: python plot_ahata.py
Requires matplotlib. Optionally pass a different full benchmark_runs.csv path.
This reads recorded measurements only. It does not run the benchmark.
"""
import csv
import statistics
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

source = Path(sys.argv[1] if len(sys.argv)>1 else "results/fair_baseline_final/benchmark_runs.csv")
out = source.parent / "plots"
out.mkdir(exist_ok=True)
with source.open(encoding="utf-8-sig",newline="") as f:
    rows = list(csv.DictReader(f))
methods = {"ga":"GA", "hill_climb":"Hill climbing", "random_search":"Random search"}
exact = {r["instance"]:r for r in rows if r["method"]=="brute_force" and r["class"]=="real"}
if not exact:
    raise ValueError("No real brute-force reference rows found.")
runs = {(i,m):[] for i in exact for m in methods}
for r in rows:
    if r["class"]=="real" and r["method"] in methods:
        runs[r["instance"],r["method"]].append(r)
for i in exact:
    budgets=[]
    for m in methods:
        a=runs[i,m]
        if len(a)!=30 or {int(r["seed"]) for r in a}!=set(range(30)):
            raise ValueError(f"Expected seeds 0 through 29 for {i} {m}")
        budgets.append({r["seed"]:int(r["evaluations"]) for r in a})
    if budgets[0]!=budgets[1] or budgets[0]!=budgets[2]:
        raise ValueError(f"Evaluation counts differ in {i}")
n={i:int(r["evaluations"]) for i,r in exact.items()}
colors=["#a3401c","#006e67","#1f3956"]
bounds=[0,100,1000,10000,float("inf")]
labels=["1–100","101–1,000","1,001–10,000","Over 10,000"]
groups=[[i for i in n if lo<n[i]<=hi] for lo,hi in zip(bounds,bounds[1:])]
fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
with (out/"success_by_size.csv").open("w",newline="",encoding="utf-8-sig") as f:
    writer=csv.writer(f)
    writer.writerow(["valid_plans","groups","method","successes","runs","success_pct"])
    for (m,name),color,marker in zip(methods.items(),colors,["^","o","s"]):
        values=[]
        for label,ids in zip(labels,groups):
            hits=[int(r["reached_optimum"]) for i in ids for r in runs[i,m]]
            rate=100*statistics.mean(hits) if hits else float("nan")
            values.append(rate)
            writer.writerow([label,len(ids),m,sum(hits),len(hits),rate])
        ax.plot(range(4),values,marker=marker,color=color,label=name,linestyle="--" if m=="hill_climb" else "-",markerfacecolor="none" if m=="hill_climb" else color)
ax.set_xticks(range(4),[f"{l}\n({len(g)} groups)" for l,g in zip(labels,groups)])
ax.set(xlabel="Valid plans scored by brute force",ylabel="Runs reaching the optimum (%)",ylim=(0,105))
ax.legend(loc="lower left")
ax.grid(axis="y",alpha=.25)
fig.savefig(out/"success_by_size.png",dpi=300)
plt.close(fig)
fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
with (out/"runtime.csv").open("w",newline="",encoding="utf-8-sig") as f:
    writer=csv.writer(f)
    writer.writerow(["instance","valid_plans","method","runtime_ms"])
    for m,name,color,marker in [("brute_force","Brute force",colors[2],"o"),("ga","GA",colors[0],"^"),("hill_climb","Hill climbing",colors[1],"s")]:
        times=[]
        for i in n:
            data=[exact[i]] if m=="brute_force" else runs[i,m]
            ms=1000*statistics.mean(float(r["seconds"]) for r in data)
            times.append(ms)
            writer.writerow([i,n[i],m,ms])
        ax.scatter(list(n.values()),times,s=18,color=color,marker=marker,label=name,alpha=.8)
ax.set(xscale="log",yscale="log",xlabel="Valid plans scored by brute force",ylabel="Runtime per group (ms)")
ax.legend()
ax.grid(alpha=.2)
fig.savefig(out/"runtime.png",dpi=300)
print(f"Saved two figures and their underlying CSVs for {len(n)} groups in {out}")
