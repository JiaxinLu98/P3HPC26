# Paper Outline / 论文大纲 (P3HPC 2026)

**Working title / 暂定标题**:
*From Faithful to Fast Everywhere: Performance, Portability, and Productivity
of a WebGPU Datalog Engine across Browsers, Native Runtimes, and GPUs*
（《从忠实到处处快：WebGPU Datalog引擎跨浏览器、native运行时与GPU的性能-可移植性-生产力研究》）

Page budget ~10 pages (SC-W format TBD by CFP). 每节标注[页数预算]与数据源。
Findings编号引用 `results/2026-07-17-findings-inventory.md`。

---

## Abstract / 摘要 [0.3p]

EN: We port gdlog's CUDA CSPA Datalog analysis to WebGPU faithfully, then
optimize along two axes (host-device protocol; kernel algorithms) as
switchable variants, and evaluate across 3 GPUs × 2 deployment forms
(browser, native) × 2 WebGPU implementations. The faithful port is exactly
correct everywhere but 0.45× CUDA; the optimized ladder reaches 2.19× in a
browser on a laptop, and 0.73×–1.25× same-card CUDA on an A100 natively —
with performance portability PP=0.84 across three platforms that CUDA
itself cannot cover. Portability limits migrate: memory capacity (solvable
by hardware), 32-bit binding ceilings (solvable by switching WebGPU
implementation), watchdog and driver-stack behavior (not solvable). 72% of
WGSL is byte-identical across all four implementations.

中文注记：摘要五要素=忠实移植正确但慢→两轴优化→三平台两部署矩阵→
PP=0.84头条→"限制随层迁移"的结论句。

## 1. Introduction / 引言 [1p]

- Motivation / 动机: GPU Datalog engines are CUDA-locked (gdlog); WebGPU
  promises one code for every vendor **and two deployment forms**（浏览器
  零安装 + native运行时）——但性能可移植性从未被系统度量。
- Approach / 方法: CRK-HACC-style two-axis variant study, extended with a
  **deployment axis** the SYCL world doesn't have（协议轴×kernel轴×部署轴）。
- Contributions / 贡献清单 (5):
  C1 忠实移植方法学+9条偏离表+三方正确性门禁 (§3)
  C2 协议阶梯V0/V1/V2与三成分性能分解 (§4, F1-F4)
  C3 三平台×两部署×两实现的系统评测: 阶梯从0.45×到反超CUDA 27% (§5, H1/H3)
  C4 实现×平台矩阵的能力/成本地图: 单价矩阵、绑定天花板、病理格 (§5, F5-F9)
  C5 P3量化: PP=0.84 cascade、0.33分歧买5.4×PP、72%字节级共享 (§6, H2/F12)

## 2. Background & Related Work / 背景 [0.75p]

- WebGPU/WGSL, Dawn vs wgpu-native, browser vs native deployment. 
- Datalog/semi-naive/CSPA + gdlog reference (cite); Souffle.
- CRK-HACC methodology (arXiv:2310.16122) — what we borrow (variant knobs,
  application efficiency, cascade/navigation) and what we add (deployment
  axis, pre-registered verdicts, unit-price microbenches).
- **Boundary statement / 姊妹篇边界**: set-op primitives from WEBGPU-SETS
  [cite]; our contributions are the engine, protocol variants, and the
  portability study（一句话划清，D1数据背书：primitives之上4.7k行）。

## 3. Faithful Porting & Correctness / 忠实移植与正确性 [1p]

- Port scope: same operator sequence, same LIE structure, launch-count
  parity (6,610 CUDA launches ≈ 6,300 dispatches). 
- **Table 1: 9-deviation table**（结构性偏离: 2GB buffer、65535 dispatch、
  TDR切片、无u64、投影特化…）[压缩到半页]
- Correctness: three-way exact gates (WebGPU=CUDA=Souffle, per-relation),
  every formal run gated; toy harness (not in paper as dataset).
- Measurement protocol: 2+5 median, cooldown, env archive, code fingerprint;
  cross-session drift note (F11尾注).
- 顺带贡献: gdlog Table 4两处计数印错的勘误。

## 4. From Faithful to Fast (single GPU) / 从忠实到快（单卡） [2.25p]

### 4.1 Anatomy of the 2× gap / V0解剖
- V0 = 0.45× CUDA on RTX. **Three-component decomposition** (F1):
  sync unit price (3ms browser/0.103ms native/20µs CUDA × 3,671 waits) +
  allocation model (forced zero-init, unattributed-wall bracket) + kernel
  implementations (ours 2.8s vs gdlog 4.7s device-side; nsys: index rebuild
  =35% of gdlog kernels). Components sum to observed totals on all three
  runtimes（对账表）.
- **Fig 1: protocol-tax-vs-delta figure**（工作量跌6个数量级、墙钟卡地板
  440/167ms——三尺度定量吻合 F4）.

### 4.2 Protocol axis / 协议轴 V0→V1→V2
- V1 indirect dispatch (waits 3440→555); V2 batched readback + pools
  (→131): exact-alloc traded for calibrated capacities + GPU guards (F15).
- RTX browser: 14.7s→6.4s→(inversion! forward-ref §5)→champion 3.0s。

### 4.3 Kernel axis + interaction / kernel轴与交互
- 4 switchable knobs (bs/fused/sortbits/soa), per-segment ablations (F10);
  **two axes mutually enabling on 6GB** (−1.43GB makes V2 fit) —— 交互不是
  加法 (A1故事)。
- WGSL cannot express CRK-HACC's register×subgroup tuning; wg-sweep flat
  on all platforms (F11) —— 调参面比CUDA窄本身是发现。

## 5. Portability: 3 GPUs × 2 deployments × 2 implementations [2.5p]

### 5.1 The capacity verdict / 容量裁决 (H3, pre-registered)
- 6GB WDDM inverts pure V2 (53.8s, ±2.6×); 40GB and 24GB UMA do not
  (+5.1% / 1.69× V0)。Knobs demote enabler→accelerator when capacity
  abundant。**httpd/postgresql: banned on 6GB, run untouched on A100 &
  M4 (F14)** — "same code, add capacity"。

### 5.2 Protocol cost is what hardware can't fix / 硬件修不了协议 (F2)
- A100: CUDA +8.3×, our v0/v1 *slower* than laptop, v2 +37% —— ladder
  compresses 7.7×→1.25×; **postgresql v2 = 0.73× (27% faster than CUDA)**;
  linux launch-bound floor。**Table 2: three-platform ladder**。

### 5.3 Implementation × platform matrix / 实现×平台矩阵 (F5-F7)
- **Table 3: unit-price matrix** (7 primitives × 2 impls × 3 platforms).
- Two pathological cells, one per implementation: wgpu/Metal wait 1.29ms
  (dose-response across ladder); Dawn/Linux-Vulkan per-object churn
  (~105ms/iter). **No implementation dominates.**
- "Browser tax" revised: implementation × backend × process model —— Chrome
  ≈ native Dawn on Metal (+11%); native wgpu 2.7× slower than the browser
  (F3)。RTX的65%浏览器税是三因子混合。
- **Table 4: binding-ceiling drift** (wgpu 2^31 on D3D12/Vulkan vs Dawn
  4GB−4 vs Chrome inherits platform): httpd V2 dies on wgpu, unlocked by
  Dawn (6,277ms, 1.05× CUDA)。Bigger GPU fixes capacity, not 32-bit
  addressing; switching implementation does (F6)。

### 5.4 Platform behavior axis / 平台行为轴 (F8, F9)
- Watchdogs: TDR fast-and-loud vs Metal silent-and-sticky (system deadlock
  case study, safety-envelope honesty); iGPU footnote (B3两条负结果)。
- HPC perimeter: WebGPU reaches GPUs with Vulkan drivers — NVIDIA
  datacenter yes, Intel PVC/AMD CDNA no; complementary to SYCL's coverage。

## 6. P3 Analysis / P3量化 [1.5p]

- **Fig 2: cascade plot** (browser column PP 0.26→1.00; native column
  v0 0.155→v2 **0.843**; CUDA partial —— can't cover the platform set)。
- **Fig 3: navigation chart** (0.33 divergence → 5.4× PP)。
- **Table 5: SLOC/divergence** — 72% WGSL byte-identical across 4
  implementations; C++ re-host = 1,138 lines; engine ≈ gdlog's size (F12)。
- Productivity narrative: one WGSL tree survives 5 dialect divergences with
  a 2-line shim (F13); per-dataset calibration is V2's productivity price。

## 7. Lessons & Recommendations / 教训与建议 [0.75p]

- For engine builders: batch the protocol before tuning kernels; budget for
  per-implementation capability cliffs; fail fast on device errors。
- For WebGPU standard/implementers: subgroup width control (iGPU cascade),
  binding-size tiers, watchdog observability, sync unit-price variance。
- For the P3 community: deployment axis belongs in portability studies;
  pre-registration + counts gates + unit-price microbenches as method。
- Threats to validity: WSL2 caveat, single-app study, M4 terminated cells,
  heisenbug quarantine, frozen-engine scratch bug (recorded)。

## Cut list / 砍稿区（进扩展版不进本文）

- soa knob细节、V2容量策略三迭代史、radix payload bug、dawn-node/Deno死路、
  Polaris环境战记(TMPDIR/socket等)、delta曲线原始数据、Aurora验证脚注可留一句。

## Figures & Tables 总预算

F1 delta-tax（已有）/ F2 cascade（已有）/ F3 navigation（已有）/
T1 deviations / T2 three-platform ladder / T3 unit prices / T4 ceilings /
T5 SLOC-divergence。≤3图5表，全部数据源已在summary文档。
