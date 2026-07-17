# A100任务书 v2（2026-07-16改版）— A100只跑native，浏览器实验取消

**用户决策**：Polaris是超算，浏览器不是其真实部署形态——**A100列只测native
（v0/v1/v2），全部浏览器实验（原E2剩余配置/E3/E4）取消**。M4 Pro仍双列。
论文平台结构改为：浏览器列=消费端设备（RTX 3060、M4 Pro）；native列=
RTX 3060、A100、M4 Pro。

## 已收集数据的处置

- **E5 CUDA基线（三数据集）**：保留，A100列的效率比分母。✔已完成
- **已跑的浏览器E2部分数据**（纯V2 5707ms翻身、V2+knobs 4048ms、30ms/决策点
  诊断）：**保留为记录性发现**，不作平台列——写论文时用途有二：①纯V2在40GB
  下不反转=内存容量归因的裁决（门禁全过，数据有效）；②"浏览器在HPC节点上
  决策点30ms（消费端10×）"=部署形态错配的负发现，正是A100改native-only的
  实证依据。已归档的bench日志不动。
- Chrome环境搭建记录（E1）保留为方法学附注。

## 待办（全部native，按序）

### N1. 同步与重建（1分钟）
```
git merge origin/main    # engine_v1/v2 + 256MB limits修复 + 本文档
cmake --build ~/cspa-native-build --config Release
```
boot打印`device limits: maxBufferSize=2147483648`=修复生效。
记得LD_LIBRARY_PATH指向libwgpu_native.so。

### N2. toy门禁
```
./cspa_native toy <dataDir> v0|v1|v2   # 各期望 VF=57/VA=114/MA=42
```

### N3. linux三变体 2+5（核心）
v0/v1/v2各7次（弃2取5中位），60s间隔，计数门禁逐次核对。
RTX 3060参照（analysis中位）：v0 5264 / v1 3862 / **v2 1360ms**。
**中心悬念：native v2 vs 同卡CUDA 794ms**——A100 kernel时间约为RTX的1/3
（浏览器E2计时括号实测0.65s vs 2.1s），native v2有机会落在800–1000ms。
追平或1.2×以内="可移植层在HPC硬件全额兑现硬件红利"，论文最硬的数字。
每变体留一份`CSPA_ITER_LOG=1`日志（协议税图的A100版）。

### N4. httpd + postgresql native（v0与v2，40GB无容量顾虑）
1. v2需先校准：`CSPA_ITER_LOG=1 ./cspa_native <ds> <dir> v2`首跑如触发
   overflow FATAL，flags会说明是pool还是newt容量——改`native/main.cpp`的
   `newtCapInit`表（为该数据集加条目）和`CSPA_POOL`，单独commit。
   若首跑直接过（默认1<<23caps+pool够用）则跳过。
2. v0直接跑（精确分配无需校准）。
3. 各2+5，计数门禁（httpd: VF=1,365,306/VA=234,237,608/MA=88,905,342；
   postgresql: VF=3,712,452/VA=223,793,861/MA=89,475,479）。
4. 对照E5同卡CUDA：httpd 5956ms / postgresql 6109ms。

### N4b. httpd native v2重试（2026-07-16主机侧已解除2GB钳制）

`git merge origin/main`重编译后，native的limits钳制从2^31放宽到min(adapter,
4GB−4)。**先看boot打印的`maxStorageBufferBindingSize`**：
- 若≈4294967292（NVIDIA Linux Vulkan常见4GB−1）→ httpd v2的VA合并目标
  （234.2M行+newtCap≈2.3GB）可绑定，重跑httpd v2×2+5；
- 若仍是2147483648（adapter自身2GB上限）→ httpd v2确认为**双层结构性不可行**
  （浏览器2GB硬上限+该adapter binding上限），写成发现，不再重试。
无论哪种结果，把boot打印的两个limit值记进结果文档（"同一limit逐平台漂移"
数据点：RTX Windows的binding上限实测就是2GB）。

### N4c. httpd v2 via Dawn后端（2026-07-16主机侧判别后新增——大概率能翻案）

主机侧判别（RTX，同一块卡同一Vulkan驱动）：**wgpu授予的
maxStorageBufferBindingSize=2^31是wgpu-core的实现钳制，不是驱动值——Dawn
同机授予4294967292（4GB−4）**。httpd v2需要的2.17GB单绑定在Dawn下可行。

```
git merge origin/main    # 带来fail-fast onError等
cmake -S native -B ~/cspa-native-build-dawn -DWEBGPU_BACKEND=DAWN
cmake --build ~/cspa-native-build-dawn --config Release
# 运行库路径: libwebgpu_dawn.so（LD_LIBRARY_PATH对应调整）
```
1. boot打印确认`maxStorageBufferBindingSize`≈4294967292（若Polaris的Dawn
   prebuilt拉不到linux-x64包或glibc不兼容→记录后放弃，结论退回"wgpu钳制+
   未能在该平台验证Dawn"）。
2. toy门禁v0/v1/v2 → linux v2一次sanity（对照wgpu的990.9ms，顺带拿到
   Dawn/wgpu实现层对比的A100数据点）→ **httpd v2×2+5**（容量表已在
   ea06e05校准，直接用）。
3. 无论成败，结果写进bigdata文档的httpd节：成功→"天花板属于wgpu实现而非
   API/硬件，跨实现可移植性解锁了数据集"（§4/§5双料发现）；失败→如实记录
   失败模式。
主机侧Dawn验证基线：toy三变体PASS、linux v1=4269ms PASS（v2在6GB本机OOM
属容量限制非路径bug——Dawn分配器不回落host内存，顺带催生了fail-fast修复）。

### N6. 协议原语单价矩阵（rtbench，5分钟×2后端）——解释Dawn 3.6×之谜

`git merge origin/main`后（带来rtbench模式+fail-fast）：
```
./cspa_native rtbench            # wgpu构建
<dawn构建>/cspa_native rtbench   # Dawn构建
```
输出5项单价（无等待submit摊销/空submit+wait/copy+wait/4B读回/256MB分配清零）。
**RTX参照（Windows）**：
| 原语 | wgpu | Dawn |
|---|---|---|
| submit-nowait摊销 | 0.019ms | 0.015ms |
| submit+wait | 0.045ms | 0.033ms |
| 读回4B | 0.643ms | 0.214ms |
| 256MB分配+清零 | 11.6ms | 9.8ms |

消费端Dawn每项都更便宜→A100上Dawn v2慢3.6×必有平台侧原因。判读：
- 若A100 Dawn的submit+wait/读回单价爆炸(≈10-20ms)→嫌疑是我们Dawn等待路径
  的ProcessEvents自旋在EPYC/Linux上劣化——报告数值，主机侧会改用
  wgpuInstanceWaitAny重实现后请你复测；
- 若单价与wgpu同量级→3.6×在别处(分配器/屏障)，iterlog对比定位。
把两组单价写进ladder文档新节"协议原语单价矩阵"（含RTX参照成4格对照）。

### N5. （可选，1小时内）nsys profile
原生Linux上nsys能拿kernel级trace（WSL2拿不到）：对CUDA gdlog linux跑一次
`nsys profile --stats=true ./CSPA ~/gdlog数据/linux`，把"gdlog设备侧~4.7s、
索引重建2.2s热点"从内部timer口径升级为profiler口径——§4成分③的硬证据。

## 交付物

- [ ] `results/<date>-a100-native-ladder.md`（linux三变体+与RTX/CUDA对照+
      N3悬念裁决）
- [ ] `results/<date>-a100-native-bigdata.md`（httpd/postgresql，含校准记录）
- [ ] `results/bench/`逐次日志归档（native-<v>-<ds>-a100-run<i>.log命名）
- [ ] （可选）nsys输出存`results/pbs/`
- [ ] E1 probe文档补一句：浏览器实验按用户决策取消，已收数据转记录性发现
- [ ] 全部commit并push分支
