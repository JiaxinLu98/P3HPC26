# Paper Outline v2 / 论文大纲v2 — 严格模仿CRK-HACC (arXiv:2310.16122) 叙事结构

**Working title / 暂定标题**:
*A Performance-Portable WebGPU Implementation of Datalog-Based Program
Analysis for Browsers, Native Runtimes, and HPC GPUs*
（对仗其标题 "A Performance-Portable SYCL Implementation of CRK-HACC for Exascale"）

CRK-HACC风格要点（写作纪律，每节遵守）：
- **编年体**：迁移→初测→"Surprisingly..."→当场溯源→逐技术优化（动机→改动→数字）→汇总→P3量化→回顾。
- 每个优化小节三拍：为什么看它/改了什么/测出多少。惊讶显式写、root cause当段破案。
- 指标(PP/divergence)与实验设置在Background先定义后使用。
- Retrospective独立成节，讲开发过程的诚实教训。
- 贡献句式："We detail... / We provide... / We compute and compare... / We provide a retrospective..."

---

## 1 INTRODUCTION [1p]

- 开场（对应他们的DOE/exascale语境）：GPU加速的Datalog引擎（gdlog等）锁死在
  CUDA/NVIDIA；与此同时程序分析的使用场景横跨开发者笔记本（各家GPU）、
  浏览器（零安装）与HPC节点——**部署形态本身就是异构的**。WebGPU是唯一
  同时覆盖三大vendor×浏览器×native的编程模型，但其性能可移植性从未被
  应用级系统度量。
- 本文：把gdlog的CSPA忠实迁移到WebGPU，沿CRK-HACC的方法学做变体研究，
  并**加一根他们没有的轴：部署形态（浏览器/native）×WebGPU实现（Dawn/wgpu）**。
- Contributions（四条，句式对仗CRK-HACC）：
  * We **detail the migration** of a CUDA Datalog engine to WebGPU, with a
    nine-item structural-deviation table and a three-way exact correctness
    methodology, providing guidance for developers targeting WGSL.
  * We **provide a detailed performance analysis** of the migrated code and
    present protocol- and kernel-level optimizations, taking application
    efficiency from 0.45× to 2.19× same-card CUDA in a browser, and to
    0.73×–1.25× on an A100 natively.
  * We **compute and compare the performance portability and code
    divergence** of the variants across three GPUs, two deployment forms,
    and two WebGPU implementations (PP=0.84 at divergence 0.33; 72% of
    WGSL byte-identical across all four implementations).
  * We **provide a retrospective**, documenting silent failure modes,
    watchdog behaviors, implementation capability cliffs, and advice for
    developers embarking on similar efforts.

## 2 RELATED WORK [0.5p]

- GPU Datalog（gdlog、GPU join文献）——本文是首个WebGPU全引擎+应用级P3研究。
- CUDA→X迁移研究（对应他们引SYCLomatic系）：我们是手工忠实移植+冻结内核。
- WebGPU compute的既有研究 + **姊妹篇WEBGPU-SETS[cite]边界声明**（原语来自
  该库；本文贡献是引擎、协议变体与可移植性研究——一句话+D1数据）。
- P3方法学（Pennycook PP、CBI、cascade/navigation）——直接沿用其工具与口径。

## 3 BACKGROUND [1.25p]

- **3.1 Datalog, CSPA, and gdlog**：semi-naive、FULL/DELTA/NEWT、CSPA规则、
  gdlog参考实现（我们对照的"CUDA原生"）；Souffle作ground truth
  （顺带勘误gdlog论文Table 4两处计数）。
- **3.2 WebGPU**：一份WGSL×{Chrome, Dawn-native, wgpu-native}×{D3D12,
  Vulkan, Metal}；与SYCL的关键差异——**部署形态多样性**（浏览器沙箱 vs
  native）与无标准库。
- **3.3 Performance Portability**（Pennycook公式，application efficiency口径，
  分母=各平台best-known含同卡CUDA）。
- **3.4 Code Divergence**（CBI的SLOC加权Jaccard）。
- **3.5 Experimental Setup**：三平台表（RTX 3060 Laptop 6GB/WDDM、A100-SXM4
  40GB/Polaris、M4 Pro 24GB UMA/Metal）+数据集（linux/httpd/postgresql规模表）
  +测量协议（2+5中位、冷却、环境指纹、**每run三关系计数门禁**）。
  [对应他们§3.4把Polaris/Frontier/Aurora和测量决策先说清]

## 4 MIGRATION TO WEBGPU [1.5p]

- **4.1 Porting Approach**：忠实=算子序列+LIE结构+launch数对齐（6,610 CUDA
  launches ≈ 6,300 dispatches）；原语层复用WEBGPU-SETS+自建radix sort/scan。
- **4.2 Structural Deviations**（他们的"Additional Fixes"位）：**Table 1 九条
  偏离**——2GB buffer上限→分块物化、65,535 dispatch上限、TDR切片、无u64、
  无函数指针→投影特化、subgroup宽度不可指定（对应他们§4.3专门讲warp vs
  sub-group的段落——我们同位置讲WGSL的subgroup差异+iGPU垃圾计数级联脚注）。
- **4.3 Correctness Tooling**：三方逐relation精确门禁（WebGPU=CUDA=Souffle）
  嵌入每次正式run；WGSL静默失败的教训预告（`meta`保留字→整encoder作废，
  详述留给Retrospective）。
- **4.4 Initial Results**（严格模仿其"Surprisingly..."两段式）：
  * V0在RTX上0.45× CUDA。**Surprisingly, per-kernel segments are within
    1.3× of CUDA**（逐段表）——差距不在kernel。
  * Root cause当段破案：每个决策点的submit+wait+readback往返在浏览器是
    3ms、native 0.103ms、CUDA ~20µs（100–1000×单价差）×3,671次等待。
    **Figure 1（协议税vs收缩delta图）**：工作量跌6个数量级、墙钟卡在每轮
    固定地板——"the protocol, not the kernels, is the gap"。
  * 第二个意外（对应他们Aurora初测不及理论峰值）：httpd在6GB上第10轮
    device lost（7.66GB>VRAM）——内存墙预告§5.2的反转故事。

## 5 OPTIMIZATION [2.25p]（每小节=动机→改动→数字，结尾rollup）

- **5.1 Indirect Dispatch (V1)**：动机=4.4的往返账单；改动=GPU-resident
  sizes+间接dispatch，waits 3,440→558；结果=6.38s（2.30× V0），与同卡CUDA
  打平（1.03×）。
- **5.2 Batched Readback (V2) — and a Surprise**：改动=池化+双缓冲+GPU guard，
  waits→131、精确分配换校准容量表；**Surprisingly, V2 runs 53.8s — 3.7×
  SLOWER than V0**（±2.6×方差）。Root cause forensics（模仿其PTX破案段）：
  工作集6.21GB>6GB VRAM→WDDM residency churn；**ballast对照实验**（冷超额
  无害、活跃集致命）钉死归因。
- **5.3 Kernel Specializations（4个可切换knob）**：bs join（删索引、probe
  −39%、**−0.93GB**）、sortbits（自适应位宽、sort −22%）、fused
  dedup−setdiff（−10%）、SoA（挖出radix payload潜伏bug——一句，详见回顾）；
  逐knob消融表。[对应他们§5.1-5.3逐技术节]
- **5.4 Two Axes Interact**：knobs的−1.43GB把V2工作集塞回显存→**inversion
  un-inverts**：champion 3.0s浏览器、2.19×同卡CUDA。单轴都不够——
  "the kernel axis *enables* the protocol axis on capacity-constrained GPUs"。
- **5.5 Optimization Results**（他们§5.4同位rollup）：**Table 2 RTX全配置表**
  （V0→champion 4.9×；含min-max与门禁标注）。

## 6 PORTABILITY EVALUATION [2p]（我们新增的轴，叙事仍编年：换平台→意外→溯源）

- **6.1 Across GPUs**：A100 native阶梯（v0比笔记本还慢16%→v2 991ms=1.25×
  CUDA；**postgresql v2反超27%**；httpd见6.3）；M4浏览器矩阵（champion
  1,534ms=2.76×V0）。**容量裁决三平台闭环**（预注册假设：6GB反转、40GB/
  UMA不反转；knobs从enabler退化为accelerator）。
  Surprise+溯源：A100上v0/v1不快反慢→per-op单价2×（EPYC/驱动栈）；
  "hardware fixes capacity, not protocol"。
- **6.2 Across Deployment Forms**：M4上Chrome≈native Dawn（+11%）而native
  wgpu比浏览器慢2.7×——**"browser tax"修正为实现×后端×进程模型三因子**；
  RTX的65%税与Polaris的30ms决策点（记录性发现）作为两端。
- **6.3 Across WebGPU Implementations**：**Table 3 单价矩阵**（7原语×2实现
  ×3平台；rtbench）；两个病理格各属一家（wgpu/Metal wait 1.29ms剂量响应；
  Dawn/Linux churn ~105ms/轮）；**Table 4 绑定上限漂移**（wgpu 2^31 vs Dawn
  4GB−4 vs Chrome随平台）——httpd V2被wgpu墙死、被Dawn解锁（6,277ms=1.05×
  CUDA）：**"no single implementation dominates; switching implementations
  is itself a portability tool"**（对仗他们的Select+Memory/Select+vISA混搭）。

## 7 PERFORMANCE, PORTABILITY & PRODUCTIVITY ANALYSIS [1.25p]

- 开场句对仗他们§6："维护哪些变体才能在PP与生产力之间取得平衡"。
- **Figure 2 cascade plot**：native列v0 0.155→v1 0.271→**v2 0.843**；
  **CUDA/gdlog的PP=0——连三平台都覆盖不了**（精确对仗他们"CUDA/HIP has a
  performance portability of zero"的名场面）；浏览器列0.26→1.00。
- **Figure 3 navigation chart**：0.33 divergence买5.4× PP（他们是divergence
  ≈0、PP 0.96；我们协议轴必须分歧才有PP——**与CRK-HACC相反方向的结论**，
  值得一段对话：kernel-level特化 vs host-protocol重构的分歧成本不同）。
- **Table 5 SLOC/divergence**（对仗其Table 2）：72% WGSL四实现字节级共享；
  C++ re-host仅1,138行；引擎规模≈gdlog（2,956 vs 2,327）。
- Productivity叙事：V2的校准表=生产力代价；5条Tint↔Naga方言分歧2行shim
  全渡过。

## 8 RETROSPECTIVE AND DISCUSSION [1p]（对仗其§7，小节化的诚实教训）

- **8.1 Silent Failure Modes**：`meta`保留字静默作废encoder→假收敛；robust
  access静默丢写（payload bug）；Dawn OOM静默级联→**fail-fast规则+计数门禁
  是测量系统的必需品**（对应他们§7.1的维护教训位）。
- **8.2 Watchdogs and the Safety Envelope**：TDR快而响亮 vs Metal静默卡死
  （httpd V0楔死GPU进程→系统死锁案例；操作员叫停的格子如实标注）——
  长跑GPU负载的可移植性包含"失败方式"。
- **8.3 Standalone Microbenchmarks Drove the Design**（直接对仗其§7.2
  "Experimenting with Standalone Kernels"）：roundtrip页与rtbench把归因
  从端到端谜团变成单价表——V1/V2的设计依据、Dawn churn与wgpu/Metal wait
  的定罪工具。
- **8.4 What WGSL Cannot Express**：寄存器×subgroup调参面不存在（wg扫描
  三平台全平坦）；给标准的建议（subgroup宽度控制、绑定尺寸tier、看门狗
  可观测性）。[对仗他们§7.3 CPU support的"意外边界"位——我们放Aurora/CDNA
  的Vulkan边界一句]
- Threats: WSL2 caveat、单应用研究、M4叫停格、海森bug隔离（config guard）。

## 9 CONCLUSION [0.4p]

- 过程复述一句+headline三连：0.45×→2.19×浏览器/1.25×–0.73× A100；
  PP=0.84（CUDA为0）；72%字节级共享+0.33分歧。
- 可推广建议（对仗他们的shuffle workaround段）：**先批协议再调kernel**；
  实现切换是可移植性工具；预注册+门禁+单价microbench方法可复制。
- Future work：绑定天花板的分片容器、V2.5、更多引擎/数据集、CPU后端类比。

---

## 与CRK-HACC结构的逐节对应表（自检用）

| CRK-HACC | 本文 | 对应关系 |
|---|---|---|
| 1 Intro (4条贡献bullets) | 1 (4条同句式) | ✓ |
| 2 Related Work | 2 | ✓ |
| 3 Background (app/PP/CD/Setup) | 3 (3.1-3.5) | ✓ 指标先定义 |
| 4 Migration (tooling/fixes/**Initial Results+Surprise**) | 4 (4.1-4.4) | ✓ 惊讶+破案同位 |
| 5 Optimization (逐技术+rollup) | 5 (5.1-5.5) | ✓ 加了5.2的反转惊讶 |
| —（无对应） | **6 Portability Evaluation** | 我们的新增轴（部署×实现） |
| 6 P3 Analysis (cascade/nav/SLOC) | 7 | ✓ 含"PP=0"名场面对仗 |
| 7 Retrospective (7.1-7.3) | 8 (8.1-8.4) | ✓ 含standalone kernels对仗 |
| 8 Conclusion | 9 | ✓ workaround建议同位 |

页数合计≈11p正文（SC-W上限按CFP裁剪；先砍6.2并入6.3、8.4并入8.1）。
图表：F1协议税、F2 cascade、F3 navigation；T1偏离、T2 RTX配置、T3单价、
T4绑定上限、T5 SLOC。全部已有。
