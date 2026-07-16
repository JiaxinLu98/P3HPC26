#!/usr/bin/env python3
"""D1: SLOC table + variant code divergence (CRK-HACC / Code Base Investigator style).

Builds each variant's file set by import closure from its entry modules,
counts SLOC (non-blank, non-comment-only lines), and reports:
  - SLOC per layer (WGSL kernels / TS host / C++ host) per variant
  - shared vs variant-specific breakdown
  - pairwise code divergence: SLOC-weighted Jaccard distance
    d(A,B) = 1 - SLOC(A∩B) / SLOC(A∪B)   (CBI's distance metric)

Usage: python tools/sloc_divergence.py   (from repo root)
"""
import os, re, sys
from itertools import combinations

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")

def sloc(path):
    n = 0
    in_block = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if in_block:
                if "*/" in s:
                    in_block = False
                    s = s.split("*/", 1)[1].strip()
                else:
                    continue
            if not s:
                continue
            if s.startswith("//"):
                continue
            if s.startswith("/*"):
                if "*/" not in s:
                    in_block = True
                    continue
                s = s.split("*/", 1)[1].strip()
                if not s or s.startswith("//"):
                    continue
            n += 1
    return n

IMPORT_RE = re.compile(r"""from\s+['"]([^'"]+)['"]""")

def resolve(cur_dir, spec):
    p = os.path.normpath(os.path.join(cur_dir, spec))
    if p.endswith(".wgsl"):
        return p if os.path.exists(p) else None
    for cand in (p + ".ts", os.path.join(p, "index.ts")):
        if os.path.exists(cand):
            return cand
    return None

def closure(entries):
    seen, todo = set(), [os.path.normpath(e) for e in entries]
    while todo:
        f = todo.pop()
        if f in seen or f is None:
            continue
        seen.add(f)
        if f.endswith(".wgsl"):
            continue
        text = open(f, encoding="utf-8", errors="replace").read()
        for spec in IMPORT_RE.findall(text):
            if spec.startswith("."):
                r = resolve(os.path.dirname(f), spec)
                if r:
                    todo.append(r)
    return seen

def rel(f): return os.path.relpath(f, ROOT).replace("\\", "/")
def is_wgsl(f): return f.endswith(".wgsl")

# ---- variant definitions ----------------------------------------------------
# Engine entries only. Shared-by-construction (program def, driver, harness)
# is reported separately and not counted in engine divergence.
V0 = closure([os.path.join(SRC, "lie.ts"), os.path.join(SRC, "ctx.ts")])
V1 = closure([os.path.join(SRC, "v1", m) for m in ("lie_v1.ts", "ctx_v1.ts", "ra_v1.ts")])
V2 = closure([os.path.join(SRC, "v2", m) for m in ("lie_v2.ts", "ctx_v2.ts", "ra_v2.ts")])

# Native C++: all native sources + the WGSL files it loads at runtime.
NATIVE_DIR = os.path.join(ROOT, "native")
native_cpp = [os.path.join(NATIVE_DIR, f) for f in os.listdir(NATIVE_DIR)
              if f.endswith((".hpp", ".cpp"))]
native_wgsl = set()
wg_ref = re.compile(r'"([^"]+\.wgsl)"')
for f in native_cpp:
    for m in wg_ref.findall(open(f, encoding="utf-8").read()):
        p = os.path.normpath(os.path.join(SRC, m.lstrip("/")))
        if os.path.exists(p):
            native_wgsl.add(p)
        else:
            print(f"WARN: native references missing WGSL {m}", file=sys.stderr)
NATIVE = set(native_cpp) | native_wgsl

# Explicit set, no closure: cspa.ts imports engine types, which would drag
# the whole V0 engine into the "shared" row.
SHARED_DRIVER = {os.path.join(SRC, f) for f in
                 ("cspa.ts", "app.ts", "perf.ts", "projections.ts", "utils.ts")
                 if os.path.exists(os.path.join(SRC, f))}
HARNESS = {os.path.join(SRC, "cpu_reference.ts")}

S = {f: sloc(f) for f in V0 | V1 | V2 | NATIVE | SHARED_DRIVER | HARNESS}
def tot(fs): return sum(S[f] for f in fs)

def split_layers(fs):
    return {f for f in fs if is_wgsl(f)}, {f for f in fs if not is_wgsl(f)}

def jaccard_d(a, b):
    u, i = tot(a | b), tot(a & b)
    return 1 - i / u if u else 0.0

out = []
out.append("## SLOC per variant (engine only; import closure from entries)\n")
out.append("| variant | WGSL kernels | host (TS/C++) | total | files |")
out.append("|---|---|---|---|---|")
for name, fs in (("V0 (faithful)", V0), ("V1 (indirect dispatch)", V1),
                 ("V2 (batched readback)", V2), ("native C++ (V0 port)", NATIVE)):
    w, h = split_layers(fs)
    out.append(f"| {name} | {tot(w)} | {tot(h)} | {tot(fs)} | {len(fs)} |")
w, h = split_layers(SHARED_DRIVER)
out.append(f"| shared program+driver (cspa/app/perf/projections) | {tot(w)} | {tot(h)} | {tot(SHARED_DRIVER)} | {len(SHARED_DRIVER)} |")
out.append(f"| correctness harness (cpu_reference, excluded) | 0 | {tot(HARNESS)} | {tot(HARNESS)} | {len(HARNESS)} |")

out.append("\n## Pairwise code divergence  d = 1 − SLOC(A∩B)/SLOC(A∪B)\n")
variants = [("V0", V0), ("V1", V1), ("V2", V2), ("native", NATIVE)]
out.append("| pair | all | WGSL layer | host layer |")
out.append("|---|---|---|---|")
for (na, a), (nb, b) in combinations(variants, 2):
    wa, ha = split_layers(a); wb, hb = split_layers(b)
    out.append(f"| {na} vs {nb} | {jaccard_d(a,b):.2f} | {jaccard_d(wa,wb):.2f} | {jaccard_d(ha,hb):.2f} |")

ts3 = [("V0", V0), ("V1", V1), ("V2", V2)]
cd = sum(jaccard_d(a, b) for (_, a), (_, b) in combinations(ts3, 2)) / 3
out.append(f"\nCode divergence (mean pairwise, TS protocol variants V0/V1/V2): **{cd:.2f}**")

allw = split_layers(V0 | V1 | V2 | NATIVE)[0]
sharedw = split_layers(V0)[0] & split_layers(V1)[0] & split_layers(V2)[0] & split_layers(NATIVE)[0]
out.append(f"WGSL shared by all four implementations: {tot(sharedw)}/{tot(allw)} SLOC "
           f"({100*tot(sharedw)/tot(allw):.0f}%), byte-identical files.")

out.append("\n## Per-file detail\n")
for name, fs in (("V0", V0), ("V1", V1), ("V2", V2), ("native", NATIVE),
                 ("shared", SHARED_DRIVER)):
    out.append(f"<details><summary>{name} ({len(fs)} files, {tot(fs)} SLOC)</summary>\n")
    for f in sorted(fs, key=rel):
        out.append(f"- {rel(f)} — {S[f]}")
    out.append("</details>\n")

print("\n".join(out))
