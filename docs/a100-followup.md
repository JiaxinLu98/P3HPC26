# A100补做清单（2026-07-16审查后）— 给a100-run分支的Claude Code

主机侧已审查a100-run分支。E5（CUDA三数据集）完成得很好；E1环境已通、
Chrome→A100的flag组合已在e1d找到。以下是缺口，按优先级执行。

## 0. 先同步修复（必做，1分钟）

```
git fetch origin && git merge origin/main   # 带来native的maxBufferSize修复
```

E6b全部崩溃的根因已在主机侧定位并修复（`native/wgpu_boot.hpp`）：
adapter报告的`maxBufferSize=u64::MAX`直接回传给requiredLimits时被wgpu按
`WGPU_LIMIT_U64_UNDEFINED`（=用默认值256MB）解释，httpd的395MB buffer
当场爆。现已钳到2GB并在boot时打印`device limits:`+不满足即FATAL。
**merge后必须重新编译native**（记得LD_LIBRARY_PATH指向libwgpu_native.so）。

## 1. E2 linux 8配置浏览器矩阵 ⟵ 本趟最高优先级

Chrome用e1d验证过的`angle-default-vk`组合（已写进jobs脚本）。8配置×2+5，
门禁照任务书。**纯V2反转裁决**（40GB下纯V2 vs V1）是整篇论文最重要的
单一数据点，务必先跑它。写`results/<date>-a100-linux-matrix.md`。

注意：E5测出A100 CUDA linux=794ms（RTX/WSL2的8.3×）——效率比的分母变了，
矩阵结果无论多快都如实报，不要因为比794ms慢而怀疑跑错。

## 2. E4 httpd/postgresql浏览器全量

先e4cal校准（LIE_DEBUG提N值→更新newtCapInit/pool，单独commit），
再V0、V1全开、V2+knobs三配置正式测量。写
`results/<date>-a100-httpd-postgresql.md`。

## 3. E6/E6b native V0重跑（修复后）

- linux 2+5：上次全败于`libwgpu_native.so`找不到——作业里
  `export LD_LIBRARY_PATH=<build>/…:$LD_LIBRARY_PATH`后先手工跑一次toy
  确认，再提交2+5。
- httpd/postgresql 2+5：merge修复后应能跑通；boot打印的
  `device limits: maxBufferSize=2147483648`是成功标志。
- 顺带`CSPA_ITER_LOG=1`各留一份逐轮日志。
- **把上次失败的run日志从results/bench/移到results/pbs/failed/**（它们
  不是测量结果，放bench/会污染归档目录），移动也commit。
- 写`results/<date>-a100-native-v0.md`。

## 3.5 E7 native V1/V2（新增，2026-07-16主机侧移植完成）

`git merge origin/main`后native支持三变体：
```
./cspa_native linux <dataDir> v1     # indirect dispatch（hash join）
./cspa_native linux <dataDir> v2     # 冠军配置（bs+fused+sortbits auto+pool）
```
先toy门禁（`./cspa_native toy '' v1|v2`），再linux各2+5。RTX参照（analysis中位）：
V1 3862ms / **V2 1360ms（同卡CUDA的4.83×）**。A100预期：native V2应逼近同卡
CUDA的794ms——这是"native WebGPU在HPC卡上兑现硬件红利"的关键测量。
httpd/postgresql的v2需先校准（CSPA_POOL env + main.cpp的newtCapInit表，
用`CSPA_ITER_LOG=1`跑一次提N值，模式同E4.1）。

## 4. E3 wg扫描（矩阵之后，优先级最低）

按任务书E3。并入matrix文档。

## 5. 文档收尾

- E1 probe文档补结论：Chrome→NVIDIA的最终flag组合（angle-default-vk的
  完整flag列表）、NVIDIA adapter下的toy门禁结果；删掉"诊断中"状态。
- 交付物清单（任务书§3）逐项打勾核对后，push分支。
