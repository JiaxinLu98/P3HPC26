#!/usr/bin/env python3
"""Protocol-tax figure: as delta shrinks, fixed per-iteration host cost eats the GPU.

Inputs (analysis SCC, linux, V0 faithful engine — identical WGSL + protocol):
  - browser log: smoke_test.js output with LIE_DEBUG=1 (console timestamps)
  - native log:  cspa_native with CSPA_ITER_LOG=1 (wall= per iteration)

Both logs contain two LIE phases (init 3 iters, analysis 28); we plot the
second. Per-iteration wall: browser = console timestamp deltas; native =
printed wall. Overlaid: total new tuples per iteration (log scale).

Usage: python tools/plot_delta_tax.py <browser.log> <native.log> <out_prefix>
"""
import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def parse_browser(path):
    """[console +T s] iter N: rel=Δd/F... — returns [(iter, wall_ms, delta_sum)] of the LAST phase."""
    rows, prev_ts, phases = [], None, []
    ts_re = re.compile(r"\[console \+([0-9.]+)s\] (.*)")
    it_re = re.compile(r"iter (\d+): (.*?) \| mem")
    d_re = re.compile(r"=Δ(\d+)/F")
    cur = []
    for line in open(path, encoding="utf-8", errors="replace"):
        m = ts_re.match(line.strip())
        if not m:
            continue
        ts = float(m.group(1))
        it = it_re.search(m.group(2))
        if it:
            n = int(it.group(1))
            if n == 1 and cur:
                phases.append(cur); cur = []
            wall = (ts - prev_ts) * 1000 if prev_ts is not None else 0.0
            cur.append((n, wall, sum(int(d) for d in d_re.findall(it.group(2)))))
        prev_ts = ts
    if cur:
        phases.append(cur)
    return phases[-1]

def parse_native(path):
    """iter N: wall=Xms rel.delta=D ... — returns last phase."""
    it_re = re.compile(r"iter (\d+): wall=([0-9.]+)ms(.*)")
    d_re = re.compile(r"\.delta=(\d+)")
    phases, cur = [], []
    for line in open(path, encoding="utf-8", errors="replace"):
        m = it_re.match(line.strip())
        if not m:
            continue
        n = int(m.group(1))
        if n == 1 and cur:
            phases.append(cur); cur = []
        cur.append((n, float(m.group(2)), sum(int(d) for d in d_re.findall(m.group(3)))))
    if cur:
        phases.append(cur)
    return phases[-1]

def main():
    b, n, out = sys.argv[1], sys.argv[2], sys.argv[3]
    B, N = parse_browser(b), parse_native(n)
    assert len(B) == len(N), f"phase length mismatch: browser {len(B)} vs native {len(N)}"
    it = [r[0] for r in B]
    bw = [r[1] for r in B]
    nw = [r[1] for r in N]
    dl = [max(r[2], 1) for r in N]  # clip 0 -> 1 for log axis (final iter)

    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax2 = ax.twinx()
    ax2.fill_between(it, dl, 1, color="0.85", zorder=0, label="new tuples/iter")
    ax2.set_yscale("log")
    ax2.set_ylabel("new tuples per iteration", color="0.45")
    ax2.tick_params(axis="y", colors="0.45")

    ax.plot(it, bw, "o-", ms=3.5, lw=1.4, color="#c0392b", zorder=3,
            label="Chrome V0 wall/iter")
    ax.plot(it, nw, "s-", ms=3.5, lw=1.4, color="#2c3e50", zorder=3,
            label="native V0 wall/iter (wgpu)")
    ax.set_yscale("log")
    ax.set_xlabel("analysis SCC iteration (linux)")
    ax.set_ylabel("wall time per iteration (ms)")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)

    # Annotate the tail floors (median of iterations whose delta sum < 1000).
    tail = [i for i in range(len(it)) if dl[i] < 1000]
    if tail:
        med = lambda v: sorted(v)[len(v) // 2]
        bfloor, nfloor = med([bw[i] for i in tail]), med([nw[i] for i in tail])
        ax.axhline(bfloor, color="#c0392b", ls=":", lw=0.9, alpha=0.7)
        ax.axhline(nfloor, color="#2c3e50", ls=":", lw=0.9, alpha=0.7)
        ax.annotate(f"browser floor ≈ {bfloor:.0f} ms/iter",
                    (it[len(it)//2], bfloor), textcoords="offset points",
                    xytext=(0, 6), fontsize=8, color="#c0392b")
        ax.annotate(f"native floor ≈ {nfloor:.0f} ms/iter",
                    (it[len(it)//2], nfloor), textcoords="offset points",
                    xytext=(0, -13), fontsize=8, color="#2c3e50")
        print(f"tail iterations (delta<1000): {len(tail)}; "
              f"browser floor {bfloor:.1f} ms, native floor {nfloor:.1f} ms, "
              f"ratio {bfloor/nfloor:.2f}x")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    print(f"wrote {out}.png/.pdf")

if __name__ == "__main__":
    main()
