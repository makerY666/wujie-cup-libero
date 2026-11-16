# 控制层受控实验脚本

这些脚本在真实 LIBERO 物理引擎上复现三题官方评测协议，用**读取特权物体位姿的脚本控制器**
替代提交策略，量化控制层的步数开销与改进空间。报告与结果见
[`docs/report/`](../docs/report/README.md)。

> 注意：控制器直接读取仿真器里的物体包围盒与位姿，因此这里的结果是**控制层上界**，
> 不是提交策略的正式成绩；脚本不调用任何模型 API。

## 环境

- 官方 LIBERO 快照 `8f1084e`（`LIBERO_ROOT` 指向该源码根目录）
- `robosuite==1.4.0`、`mujoco==2.3.7`、`numpy==1.26.4`、`torch`（CPU 版即可）、`Pillow`
- Python 3.11；Windows 用 `MUJOCO_GL=wgl`，Linux 用 `osmesa` 或 `egl`
- LIBERO 配置：`LIBERO_CONFIG_PATH` 指向包含 `config.yaml`（benchmark_root / bddl_files / init_states / assets）的目录

脚本按以下环境变量定位资源（缺省值适配本机工作区布局，可按需覆盖）：

| 变量 | 作用 | 缺省 |
| --- | --- | --- |
| `LIBERO_ROOT` | LIBERO 源码根目录 | `<repo>/third_party/LIBERO` |
| `LIBERO_CONFIG_PATH` | LIBERO config.yaml 所在目录 | `<repo>/.envtools/libero-config` |

## 脚本

| 脚本 | 用途 |
| --- | --- |
| `libero_control_eval.py` | 复现官方协议的三题评测（初始状态、种子、10 步暖机、BDDL 谓词、式(1) 计分）；支持 `fixed03/fixed10/adaptive1/gc*` 等控制模式 |
| `optimized_eval.py` | 停滞检测 + 短路径 + 夹爪时序 + 增益补偿的受控控制器（`--modes gc030` 为最终增益） |
| `topology_eval.py` | 拓扑直连（宽口物体一步到位）与逐轴增益两种变体 |
| `measure_step_gain.py` | 执行器阶跃标定：每步位移、稳态速度、α 估计 |
| `measure_gripper.py` | 夹爪闭合时序与最短可抓保持步数 |
| `audit_trajectory.py` | 单局逐段审计（直距、实际路径、步数、是否受阻） |
| `calibrate_model.py` | 步数模型拟合（α、尾项 τ、MAE）与四轮优化汇总，输出 `theory.json` |
| `capture_scenes.py` | 采集三题双视角环境截图（报告图 4） |
| `verify_scoring.py` | 用开发包 `evaluation_adapters/libero/scoring.py` 回放记录里的逐步目标轨迹，核对计分 |

## 计分口径

每局记录 `target_trace`，即每个控制步上各目标谓词是否成立。计分遵循官方规则：目标在本题结束时不再成立即失分；重新成立后，以最后一段连续成立的起点作为有效达成步数。脚本的 `report()` 与开发包 `GoalScore` 在 72 局轨迹上逐帧比对一致，可用 `verify_scoring.py` 复核。

## 运行示例

```bash
# 基线三题 × 3 初始状态 × 3 种制动策略
python experiments/libero_control_eval.py --tasks T1,T2,T3 \
  --modes fixed03,fixed10,adaptive1 --init-states 0,1,2 \
  --out docs/report/data/libero_real.json

# 停滞检测 + 短路径（夹爪时序沿用标定前的 20/18 步）
python experiments/optimized_eval.py --tasks T1,T2,T3 --modes adaptive1 \
  --init-states 0,1,2 --close-steps 20 --open-steps 18 \
  --out docs/report/data/libero_optimized.json

# 增益补偿（同上，夹爪 20/18 步）
python experiments/optimized_eval.py --tasks T1,T2,T3 --modes gc0275,gc030 \
  --init-states 0,1,2 --close-steps 20 --open-steps 18 \
  --out docs/report/data/libero_gaincomp.json

# 夹爪时序优化（12/12 步）
python experiments/optimized_eval.py --tasks T1,T2,T3 --modes gc030 \
  --init-states 0,1,2 --close-steps 12 --open-steps 12 \
  --out docs/report/data/libero_final.json

# 拓扑直连（最终配置，12/12 步）
python experiments/topology_eval.py --tasks T1,T2,T3 --variants direct \
  --init-states 0,1,2 --close-steps 12 --open-steps 12 \
  --out docs/report/data/libero_topology.json

# 标定与模型拟合
python experiments/measure_step_gain.py
python experiments/measure_gripper.py
python experiments/calibrate_model.py

# 计分核对（需要开发包的 evaluation_adapters）
KIT_RA=<开发包目录> python experiments/verify_scoring.py docs/report/data/*.json
```

`calibrate_model.py` 读取 `analysis/` 下的 JSON，默认路径指向工作区的 `report/analysis`；
在其他目录复用时，先按上面的命令把数据写到对应位置，或修改脚本顶部的 `AN` 常量。
