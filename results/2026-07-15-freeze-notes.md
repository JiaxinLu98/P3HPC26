# Freeze notes — tag `measure-v1` (2026-07-15)

Code fingerprint printed in every run log as `code: measure-v1 (frozen
2026-07-15)`. All cross-device measurements (A100 / M4 Pro / iGPU / native
Dawn) must run this tag; any fix bumps the tag and re-runs affected configs.

## Frozen measurement surface

- Variants: v0 (faithful) / v1 / v2, knobs sortbits (all), join=bs (v1/v2),
  fused (v1; v2 only WITH bs), soa (v1 with bs).
- Regression at freeze (Intel iGPU headless, toy): v0, v1, v2,
  v1+all-knobs, v2+bs, v2+bs+fused+sortbits — all CORRECTNESS PASS.
- Formal linux numbers on RTX 3060: see 2026-07-15-linux-bench-matrix.md
  and -v2-knobs-uninversion.md.

## Known issue (open, guarded out of the surface)

**v2 + fused=1 + join=hash: intermittent wrong results** (~3/8 on Intel
iGPU toy; timing-sensitive — 4/4 pass with console logging enabled;
v1+fused 6/6 stable, v2 plain 6/6 stable, v2+bs+fused 8/8 stable).
Bounded to the coexistence of the v2 fused merge chain with the
hash-index build passes; with join=bs no index code records and the
combination is stable, which is why the winning config is unaffected
(structural, not luck). app.ts now rejects the combination with a clear
message. Root cause open — candidate suspects (shared persistent size
buffers in triple roles, shared split/pack params staging) were reviewed
without a definitive finding; revisit post-deadline. §7 material: a race
surfaced only under one knob COMBINATION and only under one vendor's
scheduling — combinatorial variant surfaces need combinatorial regression.

## Device policy

- 6 GB RTX 3060 (this machine): linux/toy only. **httpd/postgresql banned**
  (A2 pushed to iteration ~20 of ~22, VA 99.83%, then hard machine
  shutdown via WDDM overflow + system pressure).
- httpd/postgresql: A100 only (V1 knobs directly; V2 requires per-dataset
  newtCapInit/pool calibration from a prior V1 run's LIE_DEBUG log).
- M4 Pro: linux ladder first; httpd feasible on 48 GB (est. 10-16 GB
  working set for v1+bs+fused), borderline on 24 GB.
