# E5 — 同卡 CUDA gdlog 基线（A100，无 WSL2 caveat）

日期：2026-07-16 ｜ 作业：PBS 7259250（debug 队列，节点 x3205c0s19b0n0）
日志：`results/bench/2026-07-16-cuda-gdlog-<ds>-run<i>.log`（21 份全存档）+
`results/pbs/e5_cuda.out`

## 环境存档

| 项 | 值 |
|---|---|
| GPU | NVIDIA A100-SXM4-40GB（`CUDA_VISIBLE_DEVICES=0`，节点共 4 张） |
| 驱动 / CUDA | 570.124.06 / nvcc 12.9（PrgEnv-nvidia） |
| OS | SLES 15 SP6，kernel 6.4.0-150600.23.109-default |
| gdlog | `harp-lab/gdlog` main @ `65a6ee9`（"added reachbility cuDF implementation (#11)"） |
| 补丁 | 仅任务书规定的一处：`test/cspa.cu` +5 行最终计数打印（`git diff --stat`: 1 file, +5）——上游删了计数打印，无此无法做正确性门禁 |
| 编译 | `cmake -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CUDA_ARCHITECTURES=80`，host 编译器 g++-12.3（SLES 默认 g++ 7.5 不支持上游要求的 C++20） |
| 运行参数 | 上游默认：block_size=512，grid_size=32×SM=3456（A100 108 SM） |
| 数据 | facts 来自 `harp-lab/gdlog-HIP` 的 `cspa_datasets.zip`（sha256 与 gdlog LFS 指针一致） |
| 协议 | 每数据集 2 弃置 warmup + 5 测量，run 间 60s 冷却；计时口径 `analysis scc time (chono):`（std::chrono 毫秒，与 WebGPU 侧 performance.now() 同口径） |

## 结果（analysis scc time (chono)，ms）

| dataset | 中位 | min–max | 7/7 计数门禁 |
|---|---|---|---|
| linux | **794** | 789–803 | PASS |
| httpd | **5,956** | 5,947–5,972 | PASS |
| postgresql | **6,109** | 6,044–6,120 | PASS |

逐轮明细（含 warmup 两轮）：

| run | linux | httpd | postgresql |
|---|---|---|---|
| w1 | 788 | 5,939 | 6,080 |
| w2 | 786 | 5,895 | 6,021 |
| 1 | 802 | 5,947 | 6,044 |
| 2 | 793 | 5,972 | 6,109 |
| 3 | 789 | 5,971 | 6,110 |
| 4 | 794 | 5,949 | 6,120 |
| 5 | 803 | 5,956 | 6,101 |

init scc time (chono)：linux 53–54ms，httpd 24–27ms，postgresql 39–40ms。
方差极小（linux 极差 1.8%）——数据中心节点无热/功耗漂移，也无 WDDM/TDR 干扰。

## 三方正确性表（每数据集 7/7 轮全部精确一致）

| dataset | VF | VA | MA | 对照 |
|---|---|---|---|---|
| linux | 5,509,641 | 30,938,106 | 13,777,625 | = Souffle 真值 = 本机 WebGPU 全变体 |
| httpd | 1,365,306 | 234,237,608 | 88,905,342 | = Souffle 真值 |
| postgresql | 3,712,452 | 223,793,861 | 89,475,479 | = Souffle 真值 |

（`value_flow_2__2_1`/`memory_alias_2__1_2` 等镜像索引计数亦两两一致。）

## 对照与观察

- **WSL2 caveat 消除**：本机 CUDA 基线（RTX 3060 Laptop，WSL2）linux 中位
  6,568ms；同一份代码原生 Linux + A100 为 794ms（8.3×）。本文档的数字
  是无虚拟化层的 datacenter 数据点，与 gdlog 论文 Table 4（A100/H100）
  同硬件级别直接可比。
- httpd 与 postgresql 首次拿到我们自己的 CUDA 数据（本机 6GB 禁跑）：
  两者 analysis 时间相近（~6s），尽管 httpd 的 VA 全量（2.34 亿）略大。
- **application efficiency 比值**（WebGPU/CUDA，同卡）：native V0 wgpu
  数据见 `2026-07-16-a100-native-v0.md`（E6/E6b 作业完成后回填此节）。

## Deviations

- 无协议偏离：三数据集均完整 2+5、60s 冷却、单卡钉定。
- 编译器从上游 README 假定的默认 g++ 换为 g++-12.3（平台强制，记录在案）。
