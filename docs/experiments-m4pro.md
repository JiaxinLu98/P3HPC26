# M4 Pro实验任务书（B2 · Apple Silicon/Metal/UMA）— 给远端Claude Code的完整指令

> 你在一台 **Apple M4 Pro** Mac上。本文档是自足任务书，逐条执行，
> **每个实验完成后立刻写结果文档**。

## 0. 项目背景（30秒）

P3HPC论文：WebGPU移植CUDA Datalog引擎gdlog的CSPA分析，仿CRK-HACC两轴方法
学——协议轴（V0→V1→V2）×内核轴（4个knob）。RTX 3060（6GB独显/WDDM）与
A100（40GB/Linux）两列已有/在测；M4 Pro是§5平台图第3列，代表**第三种内存
哲学：UMA统一内存 + Metal + 移动级功耗**。

**获取代码**：
```
git clone https://github.com/JiaxinLu98/P3HPC26.git
cd P3HPC26 && git checkout -b m4-run measure-v1.1
```
**必须用`measure-v1.1` tag**（native/与Naga修复在measure-v1之后）。数据集
不在repo里：`bash tools/fetch_data.sh`获取转换。**禁止改动src/引擎代码**；
兼容性修复在`m4-run`分支单独commit并在结果文档记录。

## 1. 铁律

1. **测量协议**：2次弃置warmup + 5次测量，报中位数+min–max。
   需先起dev server：`npm install && npm run serve`（8080端口）。
   bench.js的`<variant>`参数**整串拼进URL**，knob用引号连写：
   ```
   CHROME_PATH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
     node tools/bench.js linux 'v1&join=bs&fused=1&sortbits=auto'
   ```
   位置参数：`<dataset> <variant> [warmup=2] [runs=5] [cooldown=60]
   [timeout=300]`。默认冷却60s不可省（笔记本热控），**统一插电测并记录**。
   归档`results/bench/`。
2. **正确性门禁**：三关系计数与Souffle精确一致，7/7次：

   | dataset | VF | VA | MA |
   |---|---|---|---|
   | linux | 5,509,641 | 30,938,106 | 13,777,625 |
   | httpd | 1,365,306 | 234,237,608 | 88,905,342 |
   | postgresql | 3,712,452 | 223,793,861 | 89,475,479 |

3. **环境存档**：芯片型号/统一内存总量（先跑`sysctl hw.memsize`记录，
   24或48GB决定E4范围）/macOS版本/Chrome版本/commit。
4. 数据集：`bash tools/fetch_data.sh`或从传输包解到
   `public/data/cspa/<dataset>/`。

## 2. macOS环境要点

- Chrome路径：`CHROME_PATH="/Applications/Google
  Chrome.app/Contents/MacOS/Google Chrome"`；Mac上WebGPU走Metal，一般无需
  特殊flag；若adapter拿不到再试`CHROME_FLAGS="--enable-unsafe-webgpu"`。
- Mac无双GPU问题，不需要`--force_high_performance_gpu`。
- 无TDR/WDDM；Metal有自己的command buffer看门狗（观察项，见E5）。
- Apple GPU subgroup（simdgroup）宽度=32。
- node≥18；native侧需CMake+Xcode command line tools。

## 3. 实验清单（按此顺序）

### E1. toy烟测（门禁）
```
node tools/smoke_test.js toy 180 v0    # 期望 VF=57 / VA=114 / MA=42
node tools/smoke_test.js toy 180 v1
node tools/smoke_test.js toy 180 v2
```
（Mac上smoke_test默认headed与否都走同一块GPU，HEADED区分不再关键。）

### E2. linux 8配置矩阵（§5平台图第3列）

| 配置 | bench.js的variant参数（整串加引号） |
|---|---|
| V0 | `v0` |
| V1 | `v1` |
| V1+sortbits | `'v1&sortbits=auto'` |
| V1+bs | `'v1&join=bs'` |
| V1+fused | `'v1&fused=1'` |
| V1全开 | `'v1&join=bs&fused=1&sortbits=auto'` |
| 纯V2 | `'v2&pool=27262976'` |
| V2+knobs（冠军） | `'v2&join=bs&fused=1&sortbits=auto&pool=27262976'` |

RTX 3060参照（analysis中位）：V0 14.68s / V1 6.38s / V1全开5.63s /
纯V2 53.8s(被6GB VRAM反转) / V2+knobs 3.00s。

**核心悬念（预注册假设）**：纯V2在本机被"工作集超VRAM→WDDM residency
churn"反转。**UMA没有独立VRAM，这个病理在结构上不存在** → 预测纯V2不反转，
V2与V2+knobs的差距只剩纯kernel收益。若UMA下仍出现某种反转（如页压缩、
内存带宽争抢），是同等重要的负结果。无论哪种结果都单独成节写清楚。

### E3. wg扫描复刻
`?wg=64|128|256` × {hash,bs}，linux，V1。Apple GPU的占用模型与NVIDIA完全
不同，这一列是"CRK-HACC式逐平台调参在WGSL中可表达部分"的第三个数据点。

### E4. httpd + postgresql 浏览器全量（2026-07-16更新：24GB机型两个都跑）

RTX 3060上这两个是硬禁令数据集（httpd工作集~8GB爆6GB显存+机器硬关机史）。
UMA下总内存即"显存"，24GB（−系统占用≈16-18GB可用）两个都够：
1. 每数据集跑三配置×2+5：**V0、V1全开、V2+knobs**。V1全开/V2先跑（峰值低），
   V0最后（峰值≈活跃数据1.9×，httpd约9-11GB / postgresql约11-13GB，24GB
   放得下但要盯着）。
2. V2容量校准：src/app.ts的newtCapInit表只有linux——把A100校准值搬过来
   加条目（httpd VF 1.0M/MA 20.7M/VA 51.2M、?pool=94371840；postgresql
   VF 3.3M/MA 10.1M/VA 33.1M、?pool=44040192；tmp 2^25），属允许的配置性
   修改，单独commit。
3. **预期：httpd的V2+knobs在浏览器里撞2GB上限而不可行**（VA full 234.2M行+
   newt容量>268.4M行的单buffer——与A100上wgpu-native同一堵墙；native可换
   Dawn逃逸，**浏览器被锁死在自己实现的钳制里**）。如实记录FATAL/报错形态
   ——这是"部署形态决定能力上限"的关键证据，负结果价值不低于数字。
   postgresql的V2按A100校准值应擦线通过（2.055GB<2GB上限？注意浏览器
   maxBufferSize请求上限，可能需要微调newtCap_VA使需求压线以下）。
4. 全程`LIE_DEBUG=1`盯`peak=`；**峰值逼近(总内存−8GB)或系统重度swap
   （Activity Monitor黄/红）立即中止**——日常用机，严禁压到失稳。
5. 死亡方式如实记录（Metal看门狗/OOM kill/device lost reason）——负结果
   同样是平台数据点。"6GB独显跑不了、UMA笔记本能跑"本身就是§5结论。

### 关于gdlog（CUDA基线）：本机不适用，无需下载

gdlog是CUDA实现，Apple Silicon上无法编译运行——M4 Pro这一列**没有同卡CUDA
基线**（论文中此列的效率比锚点用同卡Souffle或跨卡说明，Metal无CUDA是平台
事实本身）。若已下载了gdlog-main，只有一个可选用途：如果不用
`tools/fetch_data.sh`，可从 `harp-lab/gdlog-HIP` 仓库（注意不是gdlog主仓库，
主仓库git-lfs已403）的 `data/dataset/cspa_datasets.zip` 手动取facts数据转
.bin。除此之外不需要对gdlog做任何事。

（可选加分项：同机跑一次Souffle做CPU锚点——`tools/cspa.dl`，
`souffle -F <facts目录> -D <输出目录> -j <线程数> tools/cspa.dl`，RTX机上
linux是21s/8线程。macOS可`brew install souffle`，装不上就跳过。）

### E5. Metal看门狗观察（穿插记录，不单独跑）
Windows TDR ~2s杀长dispatch（本机实测DXGI_ERROR_DEVICE_HUNG）、iGPU上V1
批量command buffer被杀。矩阵运行中记录：Metal是否杀长dispatch/大批量
command buffer、报错形态（device lost reason字符串）。与TDR对照写一小节。

### E6. native全阶梯（2026-07-16扩版：v0/v1/v2 × 两后端 — 不再只有V0）

```
cd native
cmake -S . -B build && cmake --build build --config Release          # wgpu→Metal
cmake -S . -B build-dawn -DWEBGPU_BACKEND=DAWN && cmake --build build-dawn --config Release  # Dawn→Metal
./build/Release/cspa_native toy '' v0|v1|v2                          # 门禁×2后端
./build/Release/cspa_native linux ../public/data/cspa v0|v1|v2       # 各2+5
```
（Mac上无`.exe`后缀；boot必看`device limits:`打印并记录——绑定上限逐平台
漂移表的Metal行：RTX Windows wgpu=2GB/Dawn=4GB−4，A100同。）
- 六组linux 2+5：{v0,v1,v2}×{wgpu,Dawn}。参照（analysis中位）：
  RTX wgpu 5264/3862/1360；A100 wgpu 6115/4401/**991**；A100 Dawn v2=3601
  （per-object churn嫌疑，M4的Dawn v2数字是该归因的第三平台证据）。
- 各留`CSPA_ITER_LOG=1`逐轮日志。
- 浏览器税参照：RTX上V0为65–66%（Chrome e2e 15550 vs native 5423/5207）。

### E6b. rtbench协议原语单价（5分钟×2后端，必跑）

```
./build/Release/cspa_native rtbench
./build-dawn/Release/cspa_native rtbench
```
7项单价（submit摊销/空wait/copy+wait/4B读回/256MB分配/4KB churn/bindgroup
churn）——单价矩阵的Metal列（现有RTX与A100各两列）。特别关注：①Apple UMA
下读回4B是否显著便宜（无PCIe）；②Dawn的per-object churn在Metal上贵不贵
（A100归因的交叉验证）。

### E6c. native大数据集（UMA让它们可行）

httpd/postgresql native v0与v2×两后端（内存足够的机型）：
- v2容量表：A100校准值已在`native/main.cpp`可参照（httpd VF 1.0M/MA 20.7M/
  VA 51.2M pool 94371840；postgresql VF 3.3M/MA 10.1M/VA 33.1M pool
  44040192）——UMA上直接沿用，overflow FATAL再调。
- **httpd v2的绑定天花板问题在Metal上如何表现**：wgpu/Metal授予的绑定上限
  是多少？Dawn/Metal呢？（A100结论：wgpu钳2^31不可行、Dawn 4GB解锁6277ms
  ≈1.05×CUDA）Metal行补齐后"天花板属于实现"的表就有三平台证据。
- 内存安全规则照§3 E4：`peak=`逼近(总内存−8GB)或系统重度swap立即中止。

## 4. 交付物清单

- [ ] `results/bench/`全部归档
- [ ] `results/<date>-m4pro-linux-matrix.md`（浏览器8配置+三平台对照+E2假设裁决）
- [ ] `results/<date>-m4pro-native-ladder.md`（6组linux+rtbench单价Metal列）
- [ ] `results/<date>-m4pro-bigdata.md`（浏览器可行性+native大数据集+绑定上限Metal行）
- [ ] Metal看门狗观察小节（并入matrix文档）
- [ ] 全部本地commit并push分支（建议分支名m4-run）

## 5. 预期异常与处置

- 计数不一致：toy→linux V0逐级定位；特别注意subgroup相关kernel（iGPU上
  出过subgroup宽度浮动的垃圾计数级联，Apple simdgroup固定32理论上安全，
  但这正是要验证的）。
- Safari/系统更新弹窗等干扰：测量期间勿动机器。
- V2容量guard触发：guard日志给出真实需求，参照
  `results/2026-07-15-v2-batched-readback.md`重校准`newtCapInit`/`?pool=`
  （允许的配置性修改，单独commit）。
- 任何协议偏离写进结果文档deviations节。
