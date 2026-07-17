#!/usr/bin/env python3
"""D2: P3HPC-style cascade plot + navigation chart.

Data: formal 2+5 analysis-SCC medians (ms) from the three platform summary
docs (results/2026-07-17-{a100,m4pro}-summary.md, 2026-07-16-rtx3060-summary.md).
Application efficiency on platform p = best-known time on p (within the same
deployment column; native column includes same-card CUDA) / config time.
PP = harmonic mean of efficiencies over platforms where the config runs;
PP is reported only for configs covering ALL platforms of their panel.

Usage: python tools/plot_p3.py  → results/figs/2026-07-17-{cascade,navigation}.{png,pdf}
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- formal medians (analysis ms) ------------------------------------------
BROWSER = {  # platforms: RTX 3060 (Chrome/D3D12), M4 Pro (Chrome/Metal)
    "V0":          {"RTX": 14676, "M4": 4234},
    "V1":          {"RTX": 6383,  "M4": 3115},
    "V1 all knobs":{"RTX": 5634,  "M4": 2418},
    "pure V2":     {"RTX": 53757, "M4": 2508},
    "V2+knobs":    {"RTX": 2996,  "M4": 1534},
}
NATIVE = {  # platforms: RTX (wgpu/Vulkan), A100 (wgpu/Vulkan), M4 (wgpu or Dawn/Metal)
    "CUDA gdlog":  {"RTX": 6568,  "A100": 794},                    # no CUDA on M4
    "native v0":   {"RTX": 5264,  "A100": 6115, "M4": 12122},
    "native v1":   {"RTX": 3862,  "A100": 4401, "M4": 4190},
    "native v2":   {"RTX": 1360,  "A100": 991,  "M4": 2053},
    "native v2 (Dawn)": {"A100": 3601, "M4": 1565},                # RTX: 6GB OOM
}

def bests(table):
    plats = sorted({p for row in table.values() for p in row})
    return {p: min(row[p] for row in table.values() if p in row) for p in plats}

def efficiencies(table):
    b = bests(table)
    return {cfg: {p: b[p] / t for p, t in row.items()} for cfg, row in table.items()}, b

def harmonic(vals):
    return len(vals) / sum(1 / v for v in vals)

def cascade(ax, table, title, all_plats):
    effs, _ = efficiencies(table)
    markers = ["o", "s", "^", "D", "v", "P"]
    for i, (cfg, e) in enumerate(effs.items()):
        ys = sorted(e.values(), reverse=True)
        xs = range(1, len(ys) + 1)
        pp = harmonic(list(e.values())) if len(e) == len(all_plats) else None
        label = f"{cfg} (PP={pp:.2f})" if pp else f"{cfg} (partial)"
        ax.plot(xs, ys, marker=markers[i % 6], ms=5, lw=1.5, label=label)
    ax.set_xticks(range(1, len(all_plats) + 1))
    ax.set_xlabel("# platforms (each line sorted by its own efficiency)")
    ax.set_ylabel("application efficiency")
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower left", framealpha=0.9)
    ax.grid(alpha=0.25)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
cascade(a1, BROWSER, "Browser column (Chrome): RTX 3060, M4 Pro", ["RTX", "M4"])
cascade(a2, NATIVE, "Native column: RTX 3060, A100, M4 Pro (+same-card CUDA)",
        ["RTX", "A100", "M4"])
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"results/figs/2026-07-17-cascade.{ext}", dpi=200)

# ---- navigation chart: PP vs code divergence (native column) ---------------
# Divergence from D1 (SLOC-weighted Jaccard vs the V0 codebase):
# V0=0.00 (base), V1=0.28, V2=0.33 (results/2026-07-15-sloc-divergence.md).
effs, _ = efficiencies(NATIVE)
nav = [
    ("native v0", 0.00),
    ("native v1", 0.28),
    ("native v2", 0.33),
]
fig2, ax = plt.subplots(figsize=(4.6, 3.4))
xs, ys, labels = [], [], []
for cfg, div in nav:
    pp = harmonic(list(effs[cfg].values()))
    xs.append(div); ys.append(pp); labels.append(cfg)
ax.plot(xs, ys, "o-", lw=1.5, color="#2c3e50")
for x, y, l in zip(xs, ys, labels):
    ax.annotate(f"{l}\nPP={y:.2f}", (x, y), textcoords="offset points",
                xytext=(8, -4), fontsize=8)
ax.set_xlabel("code divergence from V0 (SLOC-weighted Jaccard)")
ax.set_ylabel("performance portability (PP, 3 platforms)")
ax.set_xlim(-0.03, 0.45)
ax.set_ylim(0, 1.0)
ax.grid(alpha=0.25)
ax.set_title("Navigation: protocol ladder buys 5.4× PP for 0.33 divergence", fontsize=9)
fig2.tight_layout()
for ext in ("png", "pdf"):
    fig2.savefig(f"results/figs/2026-07-17-navigation.{ext}", dpi=200)

effB, bB = efficiencies(BROWSER)
effN, bN = efficiencies(NATIVE)
print("browser bests:", bB)
print("native bests:", bN)
for cfg in NATIVE:
    e = effN[cfg]
    pp = harmonic(list(e.values()))
    print(f"native {cfg}: " + " ".join(f"{p}={v:.3f}" for p, v in e.items()) +
          (f"  PP={pp:.3f}" if len(e) == 3 else "  (partial)"))
print("wrote results/figs/2026-07-17-cascade + navigation")
