# N3: A100 native 协议阶梯（linux v0/v1/v2）+ N2 toy 门禁

## 环境

- GPU: NVIDIA A100-SXM4-40GB, driver 570.124.06（Polaris，作业 7259648）
- 运行时: wgpu-native v24.0.0.2, Vulkan, subgroups=32；构建 `~/cspa-native-build`（Release）
- 引擎: `native/engine_v1.hpp` / `engine_v2.hpp`（主机侧移植，merge @0de7ff3）
- 协议: 2 弃置 warmup + 5 测量，60s 冷却；各变体附 `CSPA_ITER_LOG=1` 逐轮日志

## N2 toy 门禁

v0 / v1 / v2 全部 PASS（VF=57 / VA=114 / MA=42）。

## N3 结果（analysis scc time，中位 [min–max] ms）

| 变体 | A100 | RTX 3060 参照 | A100/RTX | vs 同卡 CUDA 794ms |
|---|---|---|---|---|
| v0 | 6114.5 [6092.9–6170.3] | 5264 | 1.16× | 7.70× |
| v1 | 4401.4 [4384.8–4421.7] | 3862 | 1.14× | 5.54× |
| **v2** | **990.9 [981.0–1003.6]** | 1360 | **0.73×** | **1.25×** |

门禁：3 变体 × 7 run 全部 CORRECTNESS PASS（VF=5,509,641 / VA=30,938,106 /
MA=13,777,625，与 Souffle 真值精确一致）。iterlog 已归档
（`results/bench/2026-07-16-native-v{0,1,2}-linux-a100-iterlog.log`）。

## 中心悬念裁决

**native v2 = 990.9ms，落在预注册区间 800–1000ms 内；对同卡 CUDA 794ms 为
1.25×**——略超 1.2× 目标线但同量级。三点结构性观察：

1. **v2 是唯一吃到大卡红利的档位**：RTX→A100，v0 慢 16%、v1 慢 14%（每轮
   等待×平台 launch 延迟主导，SM 数量帮不上忙），v2 反而快 37%（批量协议把
   同步/launch 间隙压到只剩 kernel 时间，A100 的吞吐才显形）。协议轴在 HPC
   硬件上从"优化"升级为"必要条件"。
2. **对 CUDA 的 1.25× 里还有已知成分**：nsys（N5，profiler 口径）测得 CUDA
   侧总 kernel 时间 ~507ms（analysis 855ms 带 profile 开销），其中
   `calculate_index_hash` 178ms（34.9%）是 gdlog 的索引重建热点——两边
   算法结构不同（gdlog 重索引 vs 本引擎 sort-merge），1.25× 不是"WebGPU 税"
   的直接读数。
3. 与浏览器侧对照（E2 记录性数据）：同卡 Chrome V2+knobs 4048ms → native v2
   990.9ms，**浏览器税 4.1×**（linux，决策点 30ms 级的 HPC 节点 Chrome 环境）；
   消费端 RTX 上该比值仅 2.2×（2996/1360）。部署形态错配的定量注脚。

## Deviations

- 测量中二进制存在演进（同一作业内，均只影响未在跑的代码路径）：v0/v1 runs
  用 @ea06e05（2GB 钳值，boot 打印 maxBufferSize=2147483648），v2 runs 用
  @8e9490b（4GB 钳值 + 绑定天花板钳制，打印 maxBufferSize=4294967296）。
  两个 commit 间 v0/v1/v2 的 linux 语义与定容行为零差异（改动仅涉及
  httpd/postgresql 容量表、scratch b 项上界、钳值常数），run 日志内指纹可核。
- 协议无偏离：全部 2+5 + iterlog，60s 冷却。
