# N4: A100 native 大数据集（httpd / postgresql，v0 + v2）

## 环境

- GPU: NVIDIA A100-SXM4-40GB, driver 570.124.06（Polaris；v0=作业 7259486/e6b，
  v2=作业 7259666/n4 第五轮）
- 运行时: wgpu-native v24.0.0.2, Vulkan, subgroups=32
- 协议: 2 弃置 warmup + 5 测量，60s 冷却；v2 各附 iterlog（校准探针即 iterlog run）

## 结果（analysis scc time，中位 [min–max] ms）

| 数据集 | CUDA gdlog | native v0 | native v2 (wgpu) | native v2 (Dawn) | v0/CUDA | 最优 v2/CUDA |
|---|---|---|---|---|---|---|
| httpd | 5956 | 21423.6 [21341.4–21505.6] | 不可行（见下） | **6277.3 [6258.4–6308.9]** | 3.60× | **1.05×** |
| postgresql | 6109 | 22127.2 [22121.6–22139.2] | **4482.8 [4479.2–4502.3]** | 未测 | 3.62× | **0.73×** |

门禁：httpd v0 7/7、httpd v2(Dawn) 7/7、postgresql v0 7/7、postgresql v2 7/7
全部 PASS（计数与 Souffle 真值精确一致）。

**postgresql v2 反超同卡 CUDA 27%**——linux 阶梯（1.25×）的结论在大数据集上
放大：批量协议 + A100 吞吐把 22.1s 的 v0 压到 4.5s，且比 CUDA 实现更快。
"可移植层在 HPC 硬件全额兑现硬件红利"于两个规模档位成立。

## httpd v2：WebGPU 单绑定 2^31 天花板（能力悬崖，非 bug）

V2 的无同步合并要求 full 容器按 `full.count + newtCap` 上界预留：httpd VA 在
iter8 即需 271,842,306 行 × 8B = **2.17GB 的单一 storage 绑定**。本栈
`maxStorageBufferBindingSize` 硬上限 2^31（`maxBufferSize` 放宽到 4GB 生效，
但 adapter 的绑定上限就是 2GB）→ 引擎以明确 FATAL 拒绝（信息含行数/GB/上限）。

- httpd VA **终态** 234M 行（1.87GB）本身放得下——放不下的是无 readback 时
  必须预留的合并余量。恢复逐轮同步（v0 精确分配）即可跑（v0 畅通，21.4s）。
- postgresql 擦线通过：硬需求 256.9M 行 = 2.06GB，距天花板余 4%。
- CUDA 同数据同卡无此约束（64 位指针寻址）。**同一份代码换更大的卡能解决
  容量反转（E2），却解不了抽象层的 32 位绑定寻址**——§5 平台可移植性
  的能力悬崖负结果，与 E2 的正结果（40GB 消解 6GB 反转）构成对照组。

## N4c: Dawn 后端翻案（httpd v2 解锁）

主机侧判别（RTX 同驱动）预言 2^31 是 wgpu-core 钳制而非驱动值——A100 复核
成立：**Dawn（chromium/7187 prebuilt）同一 Vulkan 驱动授予
`maxStorageBufferBindingSize=4294967292`（4GB−4）**。作业 7259713：

- toy v0/v1/v2 门禁 PASS ×3（Dawn 后端）。
- **httpd v2 = 6277.3ms [6258.4–6308.9]，7/7 PASS**——2.17GB 单绑定畅通，
  对同卡 CUDA 1.05×，追平。**天花板属于 wgpu-core 实现，不属于 WebGPU API
  或硬件；跨实现可移植性（同一份 WGSL 零改动换运行时）解锁了数据集。**
- 实现轴代价的另一面：linux v2 sanity（Dawn 单次）= 3601.2ms vs wgpu 990.9ms
  （3.6×）。Dawn C API 无 poll，阻塞等待走 OnSubmittedWorkDone+ProcessEvents；
  小迭代负载（linux，31+ 轮微批）下实现层同步成本主导，大批量负载（httpd，
  每轮工作量大一个量级）下两实现几乎无差。**wgpu 快但钳容量、Dawn 全容量但
  同步贵——实现选择是负载形态的函数**，§4 实现轴的完整故事。

## 校准与修复记录（各独立 commit，失败探针日志按后缀归档 results/pbs/failed/）

1. `ea06e05` 容量表：httpd/postgresql `newtCapInit` + 数据集默认 pool
   （A100 e4cal LIE_DEBUG 峰值 ×1.1：httpd VF 1.0M/MA 20.7M/VA 51.2M pool
   94371840；postgresql VF 3.3M/MA 10.1M/VA 33.1M pool 44040192；tmp 2^25）。
   首轮探针 FATAL flags=2（union，默认 1<<23）→ `*.uncalibrated.log`。
2. `4d583ba` 引擎修复：setop scratch b 项漏 fullMax（merge 相 setDiff 以 full
   为 b 操作数）；httpd b=120.9M vs cap 99.1M、postgresql 52.5M vs 46.2M。
3. `a1b970a` 设备钳值 2GB→4GB（`CSPA_MAX_BUFFER` 可覆写）：VA full 容器单
   allocation 2.63–2.97GB 被 2GB 钳值拒绝（SIGABRT 级联）→ `*.2gbcap.log`。
4. `8e9490b` full 容器增长钳到绑定上限 + 超限明确 FATAL；boot fflush 保证
   abort 后 device limits 打印可见 → httpd `*.bindlimit.log`（含天花板 FATAL）。

## Deviations

- v0 数据复用当日早前 e6b 作业（256MB 修复后、协议相同、门禁全过），未重跑。
- v2 校准探针即 iterlog run（协议允许：校准方法论沿用 E4.1/browser 先例）。
- 协议无偏离：全部 2+5，60s 冷却。
