# Polaris (ALCF) runbook — B1: the A100 platform point

Goal on this platform (experiment-plan B1):
1. linux full ladder + knob matrix (2+5 protocol) — un-inverted-ladder check
   on big VRAM (prediction: V2+knobs fastest, plain V2 no longer inverted);
2. httpd + postgresql FULL runs (banned on the 6 GB laptop);
3. same-device CUDA gdlog baseline (kills the WSL2 caveat; gdlog paper
   Table 4 used A100/H100 — direct comparability);
4. no-TDR observations (datacenter Linux has no display watchdog — the
   TDR slicing constraint vanishes; note any behavioural differences).

Everything runs the frozen tag: verify `code: measure-v1` in every log.

## 0. Transfer

On your machine:
```
cd D:\UIC\PhD\research\P3HPC
tar --exclude=node_modules --exclude=dist -czf cspa-webgpu.tar.gz cspa-webgpu
scp cspa-webgpu.tar.gz <user>@polaris.alcf.anl.gov:~/
```
Data .bin files are inside public/data/ EXCLUDED from git but included in
the tar unless you excluded them — they are required (compute nodes have
no internet; anything downloaded must happen on the login node).

## 1. Probe (decides everything)

```
tar xzf cspa-webgpu.tar.gz && cd cspa-webgpu
bash tools/polaris_probe.sh                      # login node
qsub -I -A <project> -q debug -l select=1,walltime=0:30:00 -l filesystems=home
bash tools/polaris_probe.sh                      # compute node (has the GPUs)
```
(Queue/account flags: check current ALCF docs; the above is the usual shape.)

Decision table:
| probe result | consequence |
|---|---|
| Vulkan ICD MISSING on compute node | No WebGPU on Polaris at all (C++ would not help — wgpu/Dawn also need Vulkan). Run only the CUDA baseline here; do the WebGPU-on-A100 point on a cloud A100 with a full driver. |
| ICD present + deno subgroups:true | Path A viable — report back, the Deno shim (app_deno.ts) gets written and tested on the laptop first. |
| ICD present + apptainer | Path B viable — browser-on-A100, the headline configuration (the study is about IN-BROWSER WebGPU). |

## 2. Path B — headless Chrome in Apptainer (primary)

Build the image ON THE LOGIN NODE (needs internet):
```
apptainer build chrome-node.sif docker://node:22-bookworm
# chrome inside: either a .def that apt-installs google-chrome-stable, or
# simplest: download chrome-for-testing zip on the login node and bind-mount:
npx @puppeteer/browsers install chrome@stable --path $HOME/chrome
```

Run (compute node, inside the repo):
```
apptainer exec --nv chrome-node.sif bash -c '
  cd ~/cspa-webgpu && npm ci &&
  (npx webpack serve --port 8080 >/tmp/serve.log 2>&1 &) && sleep 15 &&
  export CHROME_PATH=$HOME/chrome/chrome/linux-*/chrome-linux64/chrome
  export CHROME_FLAGS="--use-angle=vulkan --enable-features=Vulkan,WebGPU"
  node tools/smoke_test.js toy 120 v0'
```
- `--nv` maps the NVIDIA driver into the container (includes the Vulkan ICD
  if the host has it).
- **First thing every run: check the `adapter:` line — must be
  vendor=nvidia. `vendor=swiftshader` = CPU fallback, numbers invalid.**
- HEADED is meaningless here; headless picks the only GPU. Pin one GPU per
  run: `CUDA_VISIBLE_DEVICES=0` (nodes have 4×A100).
- If Chrome complains about /dev/shm: add `--shm-size` equivalent via
  `APPTAINER_BIND=/dev/shm` or Chrome flag `--disable-dev-shm-usage`.

Measurement order (each archives to results/bench/ automatically):
```
node tools/smoke_test.js toy 120 v0            # correctness gate ×3 variants
node tools/bench.js linux v0
node tools/bench.js linux v1
node tools/bench.js "linux&sortbits=auto&join=bs&fused=1&soa=1" v1
node tools/bench.js "linux&pool=27262976" v2                     # plain V2: inverted here? (prediction: no)
node tools/bench.js "linux&pool=27262976&join=bs&fused=1&sortbits=auto" v2
# wg sweep replication (per-platform drift question):
node tools/smoke_test.js "linux&join=bs&wg=64" 300 v1   # + wg=128
# datasets (THE reason we're here):
node tools/smoke_test.js "httpd&join=bs&fused=1&sortbits=auto" 1800 v1
node tools/smoke_test.js "postgresql&join=bs&fused=1&sortbits=auto" 1800 v1
```
httpd/postgresql V2 needs calibration first: run V1 with LIE_DEBUG=1, take
max per-iteration N values ×1.1 → newtCapInit table (app.ts, add a
`dataset === 'httpd'` block), pool ≥ max join total (grow until flags bit 1
stays silent). Note: httpd VA is 2.34e8 — check set-op capacity
(ctx capacity 2^29 covers it) and expect multi-GB pools; A100 40/80 GB is
the point.

## 3. CUDA gdlog baseline (always possible)

```
module load cuda   # or PrgEnv-nvidia; A100 = sm_80
git clone https://github.com/harp-lab/gdlog && cd gdlog
# PATCH (correctness prints are commented out upstream) — uncomment the
# "<rel> full size:" prints at the end of test/cspa.cu analysis_bench
# (5 lines, see our WSL copy or results/2026-07-15-cuda-baseline-formal.md).
mkdir build && cd build && cmake .. -DCMAKE_CUDA_ARCHITECTURES=80 && make CSPA
# datasets: convert .facts from the same zip (tools/fetch_data.sh notes)
for i in 1 2 3 4 5 6 7; do ./CSPA ~/cspa_data/linux; sleep 60; done  # 2+5
# then httpd / postgresql the same way (Table 4 comparability).
```
Counts must equal the 3-way table (VF 5,509,641 / MA 13,777,625 /
VA 30,938,106 for linux). Use the `(chono)` wall numbers as the WebGPU
counterpart metric.

## 4. What to bring back

- results/bench/*.json + .log (everything auto-archived), plus the CUDA
  run logs. The environment archive lines (code/adapter/subgroupSize/
  features) are what make the numbers admissible.
- Per-iteration LIE_DEBUG logs for httpd/postgresql first runs
  (V2 calibration + the delta-curve figure D3).

## Known expectations / watch-fors

- No TDR: V1/V2 batched packets are safe here — if anything, try whether
  larger TDR_SLICE... (do NOT edit frozen code for measurement runs; note
  observations only).
- V2 heisenbug guard: v2+fused requires join=bs (enforced in app.ts).
- Subgroup width on A100 = 32 fixed → the Intel width hazard does not apply.
- powerPreference is irrelevant (single visible GPU with CUDA_VISIBLE_DEVICES).
