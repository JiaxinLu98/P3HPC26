# E2: A100 linux 8配置浏览器矩阵（§5平台图第2列）

## 环境

- GPU: NVIDIA A100-SXM4-40GB, driver 570.124.06（Polaris 计算节点，无 TDR/WDDM）
- Chrome: 151.0.7922.34（Chrome for Testing, headless=new, no sandbox）
  flags（e1d 验证的 angle-default-vk 组合）：
  `--use-angle=vulkan --enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan,WebGPU --disable-vulkan-surface --enable-gpu --disable-dev-shm-usage`
- OS: SUSE Linux Enterprise Server 15 SP6（Polaris）；CPU: AMD EPYC（登录说明见 polaris-runbook）
- 代码: `measure-v1.1` tag 起的 `a100-run` 分支（本文档时点 `279621c`）；bench 协议 2+5，60s 冷却
- adapter 字符串: `vendor=nvidia architecture=ampere`（headless 下 device/description 为空）
- 作业: `jobs/e2a_linux_matrix.pbs`（配置1–4）+ `jobs/e2b_linux_matrix.pbs`（配置5–8，纯V2排首位保护裁决点）；PBS 输出 `results/pbs/e2{a,b}_matrix.out`

## 正确性门禁

8 配置 × 7 run 全部通过：VF=5,509,641 / VA=30,938,106 / MA=13,777,625，与 Souffle 真值精确一致，countsStable=true。

## 结果（analysis 中位 ms，[min–max]，5 次测量）

| 配置 | A100 analysis | A100 e2e | RTX 3060 参照 | A100/RTX |
|---|---|---|---|---|
| V0 | 11068.7 [10844.0–11281.4] | 11671.4 | 14680 | 0.75× |
| V1 | 5432.7 [5398.4–5435.0] | 5940.0 | 6380 | 0.85× |
| V1+sortbits | 5396.2 [5350.7–5427.8] | 5919.3 | — | — |
| V1+bs | 4730.8 [4629.2–4752.1] | 5207.5 | — | — |
| V1+fused | 5369.1 [5344.1–5377.2] | 5877.0 | — | — |
| V1全开 | 4500.3 [4493.3–4542.1] | 4987.6 | 5630 | 0.80× |
| 纯V2 | 5707.5 [5502.8–5734.5] | 6436.9 | 53800（反转） | 0.11× |
| V2+knobs | 4048.2 [3933.9–4097.9] | 4659.0 | 2996 | **1.35×（更慢）** |

同卡基线：CUDA gdlog linux = 794ms（E5）；native wgpu V0 = 6076ms（E6）。

## E2 预注册假设裁决（本实验最重要数据点）

**裁决：容量反转在 40GB 上消失。**

- RTX 6GB：纯V2 53.8s vs V1 6.38s —— 8.4× 反转（工作集 6.21GB → WDDM churn）。
- A100 40GB：纯V2 5707.5ms vs V1 5432.7ms —— **+5.1%**，反转消失；残余差距量级
  属于 V2 的批量读回延迟结构，而非容量 churn。
- V2+knobs（4048）快于 V1 全开（4500）10%：**bs+fused 从"使能"（把 V2 从反转中
  救出）退化为纯"加速"**——与预注册假设方向一致，两轴交互结论修正为
  "knob 对 V2 的增益依赖容量余量，容量充足时退化为常规加速"。

## 平台观察：A100 绝对值反而不如笔记本 RTX（重要负结果信号）

同一份代码，CUDA 侧 A100 比 RTX/WSL2 快 8.3×（6568→794ms），但浏览器侧冠军配置
**A100 比 RTX 慢 35%**（4048 vs 2996ms）。V2+knobs 单次 run 的分段表显示：

- GPU 忙时合计 ≈ **658ms**（与同卡 CUDA 794ms 同量级——kernel 本身在 A100 完全正常）
- 墙钟大头：`join:tmpread-wall` 2479ms（84 次读回等待）+ `lie:merge-wall` 1719ms
- 即 **GPU 利用率 ≈ 16%**，~8000 次微 dispatch 之间的 launch/同步间隙主导

判别（与主机侧 H1/H2 框架对照）：native V0（无 Chrome）A100 = 6076ms vs RTX native
5423ms——绕开浏览器后 A100 仍不快反慢 12%，指向 **H2：小迭代 Datalog 负载在数据中心
平台上 launch/latency-bound**（EPYC 弱单核 + 服务器驱动栈的单次提交成本 × linux
数据集的小 kernel 形态），而非 Chrome 环境畸形独致。E4 httpd/postgresql（每轮工作量
大一个量级）将给出利用率上去后的对照分量；E3 wg 扫描结果出来后并入本文档。

## Deviations

- e2b 变体顺序调整：纯V2 提到首位（保护裁决数据点不被 walltime 截断），其余按任务书。
- 协议无偏离：全部 2+5、60s 冷却、timeout 600s，无重跑。

## E3 wg 扫描（平台漂移问题，作业 7259542）

linux V1，`?wg=64|128|256` × {hash, bs}，2+5，门禁全过：

| join | wg=64 | wg=128 | wg=256 | 参照（默认 wg） |
|---|---|---|---|---|
| hash | 5412.3 [5377.2–5474.6] | 5507.5 [5497.6–5520.1] | 5389.7 [5357.9–5471.2] | V1 = 5432.7 |
| bs | 4673.9 [4638.8–4722.2] | 4643.9 [4541.7–4695.0] | 4643.6 [4631.8–4730.9] | V1+bs = 4730.8 |

结论：
1. **hash 对 wg 完全 flat（±2%）**——复现 RTX 3060 结论；SM 数差一个量级
   （108 vs 30）不改变 wg 不敏感性。
2. **RTX 上 bs wg=64 的 15% 劣化在 A100 不复现**（4674ms，反而是 bs 组最快点
   之一）——平台漂移点：该劣化是笔记本 Ampere 的特性，不可外推。bs 三点
   相对默认 wg 均持平偏快（-1~2%），与 launch-bound 主导（kernel 内形态
   次要）的 E2 拆解一致。
