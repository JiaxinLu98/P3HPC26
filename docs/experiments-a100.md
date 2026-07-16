# A100实验任务书（B1 · Polaris/ALCF）— 给远端Claude Code的完整指令

> ⚠️ **2026-07-16改版：本文档的浏览器实验（E2剩余/E3/E4）已按用户决策取消**
> ——Polaris是超算，浏览器不是其真实部署形态，A100列只测native。
> **现行任务书是 `docs/a100-followup.md`（v2）**，本文档仅保留E1/E5的
> 环境与协议细节供参照。

> 你在一台配备 **NVIDIA A100（40GB）** 的Linux机器上（Argonne Polaris）。
> 本文档是完整任务书；环境搭建细节（Apptainer+Chrome、传输、probe）见
> `docs/polaris-runbook.md`。逐条执行，**每个实验完成后立刻写结果文档**。

## 0. 项目背景（30秒）

P3HPC论文：WebGPU移植CUDA Datalog引擎gdlog的CSPA分析，仿CRK-HACC SYCL论文
（arXiv:2310.16122）的两轴方法学——**协议轴**（V0忠实版→V1 indirect
dispatch→V2批量读回）×**内核轴**（4个可切换knob）。本机（RTX 3060 Laptop
6GB）矩阵已全部完成；A100是§5平台图第2列，且承担本机跑不了的大数据集。

**获取代码**：
```
git clone https://github.com/JiaxinLu98/P3HPC26.git
cd P3HPC26 && git checkout measure-v1.1
```
**必须用`measure-v1.1` tag**，不要用`measure-v1`（native/与`prefix_sum.wgsl`
的Naga修复在v1之后）。日志自带`code: measure-v1`指纹。数据集不在repo里：
`bash tools/fetch_data.sh`获取转换。**禁止改动src/下的引擎代码**——如遇兼容
问题必须修复，单独commit并在结果文档中记录diff（新commit基于tag建分支，如
`git checkout -b a100-run measure-v1.1`）。

## 1. 铁律

1. **测量协议**：每配置 **2次弃置warmup + 5次测量，报中位数+min–max**。
   浏览器侧用bench.js（需先起dev server：`npm install && npm run serve`，
   8080端口）。`<variant>`参数是**整串拼进URL的**，knob用引号连写：
   ```
   node tools/bench.js linux v0
   node tools/bench.js linux 'v1&join=bs&fused=1&sortbits=auto'
   node tools/bench.js linux 'v2&join=bs&fused=1&sortbits=auto&pool=27262976' 2 5 60 600
   ```
   位置参数：`<dataset> <variant> [warmup=2] [runs=5] [cooldown=60]
   [timeout=300]`；`CHROME_PATH`/`CHROME_FLAGS`环境变量按机器覆盖。
   自动归档`results/bench/`。
2. **正确性门禁**：7次run的三关系计数必须全部与ground truth精确一致，
   否则该配置作废并调查。Ground truth（我们自己跑的Souffle，勿用gdlog论文
   Table 4——它printings有错）：

   | dataset | VF | VA | MA |
   |---|---|---|---|
   | linux | 5,509,641 | 30,938,106 | 13,777,625 |
   | httpd | 1,365,306 | 234,237,608 | 88,905,342 |
   | postgresql | 3,712,452 | 223,793,861 | 89,475,479 |

3. **环境存档**：每份结果文档开头记录GPU型号/驱动/Chrome版本/OS/
   代码commit。A100无TDR、无WDDM——这本身是观察项，遇到与本机行为不同处
   （如长dispatch不被杀）明确记录。
4. 数据集`.bin`不入版本库：`bash tools/fetch_data.sh`重取或从传输包解出到
   `public/data/cspa/<dataset>/`。

## 2. 实验清单（按此顺序）

### E1. Probe（先决条件）
按`docs/polaris-runbook.md` §1。产出：WebGPU adapter信息、subgroups/
timestamp-query可用性、subgroup宽度（期望32）。任何feature缺失→停下写报告。

### E2. linux 8配置矩阵（§5平台图第2列）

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

本机参照值（RTX 3060, analysis中位）：V0 14.68s / V1 6.38s / V1全开5.63s /
纯V2 53.8s(反转) / V2+knobs 3.00s。

**核心悬念（预注册假设）**：本机纯V2被6GB VRAM反转（工作集6.21GB→WDDM
churn）。A100 40GB无容量约束 → **纯V2应不再反转**，bs+fused从"使能"退化为
纯"加速"。若纯V2仍慢于V1，两轴交互结论需要修正——这是本实验最重要的单一
数据点，无论结果如何都写进结果文档。

### E3. wg扫描复刻（平台漂移问题）
`?wg=64|128|256` × {hash, bs}，linux，V1。本机结论：Ampere笔记本卡上flat
±4%（bs仅wg=64劣化15%）。A100同为Ampere但SM数/带宽差一个量级。

### E4. httpd + postgresql 全量（本机硬禁令数据集，来A100的首要理由）

1. **先校准V2容量**：对每个数据集先跑一次
   `HEADED=1 LIE_DEBUG=1 node tools/smoke_test.js <dataset> 1200 v2`
   （或V1全开若V2容量不足首跑失败），从日志提取各relation的newt峰值与
   join total峰值，更新`src/app.ts`的`newtCapInit`表和`?pool=`（单独commit，
   属允许的配置性修改）。校准方法论见
   `results/2026-07-15-v2-batched-readback.md`。
2. 正式测量：V0、V1全开、V2+knobs三配置×2+5（httpd的V0可能极慢，
   timeout给足3600s；若V0单次>30min可降为1+3并记录偏离）。
3. 记录显存峰值（日志`peak=`字段）——httpd V0在本机瞬时峰值7.66GB撑爆6GB，
   A100上它只是个中等负载；"同一份代码，换容量就能跑"是可移植性结论。

### E5. 同卡CUDA gdlog基线（application efficiency，无WSL2 caveat）

从GitHub新下载 `harp-lab/gdlog`（main分支）。**对上游代码的全部必需修改只有
一处**（已与上游全树diff核对过，2026-07-16）：

**修改 `test/cspa.cu`**：在 `analysis scc time (chono):` 的打印之后、
`"join detail: "` 打印之前（上游main约370行处），插入以下5行——上游把最终
计数打印删了，没有这5行就无法做正确性门禁：

```cpp
    std::cout << "value_flow_2__1_2 full size: " << value_flow_2__1_2->full->tuple_counts << std::endl;
    std::cout << "value_flow_2__2_1 full size: " << value_flow_2__2_1->full->tuple_counts << std::endl;
    std::cout << "memory_alias_2__1_2 full size: " << memory_alias_2__1_2->full->tuple_counts << std::endl;
    std::cout << "memory_alias_2__2_1 full size: " << memory_alias_2__2_1->full->tuple_counts << std::endl;
    std::cout << "value_alias_2__1_2 full size: " << value_alias_2__1_2->full->tuple_counts << std::endl;
```

其余一律不改：计时口径用上游自带的 `analysis scc time (chono):` 行
（std::chrono毫秒，与WebGPU侧performance.now()同口径；内部timer行只用于
分段对照）。

**编译**（A100=sm_80；Polaris上先`module load cudatoolkit`）：
```
cd gdlog-main && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CUDA_ARCHITECTURES=80
make CSPA -j
```

**数据**：gdlog主仓库git-lfs已禁用（403），facts文件从
`harp-lab/gdlog-HIP` 仓库的 `data/dataset/cspa_datasets.zip` 取（sha256与
LFS指针一致，我们核对过），解出每数据集的 `assign.facts` +
`dereference.facts` 两个文件放同一目录。

**运行与协议**：
```
./CSPA /path/to/linux    # 2次warmup+5次测量，run间60s冷却
```
每次run核对5行计数与Souffle真值精确一致。数据集：linux + httpd +
postgresql。产出三方正确性表 + 各数据集效率比。本机参照：linux中位6568ms
（WSL2）。

### E6. native V0端到端（顺手，一列浏览器税数据）
```
cd native && cmake -S . -B build && cmake --build build --config Release
cd build/Release && ./cspa_native linux ../../public/data/cspa   # 2+5
```
与eclat_cpp同发行版（wgpu-v24.0.0.2），Vulkan+subgroups在Polaris已验证过。
subgroup宽度假定32（正确）。对照同卡Chrome V0得A100的浏览器税。
可选：`CSPA_ITER_LOG=1`逐轮日志喂`tools/plot_delta_tax.py`复刻协议税图。

## 3. 交付物清单

- [ ] `results/bench/`全部json+log归档
- [ ] `results/<date>-a100-linux-matrix.md`（8配置表+与RTX对照+E2假设裁决）
- [ ] `results/<date>-a100-httpd-postgresql.md`（含校准过程与新容量表）
- [ ] `results/<date>-a100-cuda-baseline.md`（三数据集效率比+三方正确性）
- [ ] `results/<date>-a100-native-v0.md`（可选）
- [ ] wg扫描结果并入matrix文档
- [ ] 全部本地commit（离开前`git log --oneline`核对），整个repo打包带回

## 4. 预期异常与处置

- Chrome headless在无X环境需`--headless=new --no-sandbox --use-angle=vulkan
  --enable-unsafe-webgpu --enable-features=Vulkan`（详见polaris-runbook）；
  `bench.js`支持`CHROME_PATH`/`CHROME_FLAGS`环境变量。
- 计数不一致：先跑toy（`node tools/smoke_test.js toy 180 <variant>`，
  VF=57/VA=114/MA=42），再linux V0，逐级定位。
- A100上若V2+knobs的pool/容量表触发overflow guard：guard日志会打印真实
  需求，按E4.1流程重校准——linux的校准值是6GB卡上标的，40GB卡可放宽。
- 任何实验偏离协议（次数、超时、配置改动）都写进结果文档的deviations节。
