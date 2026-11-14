# 慧眼巧手 · 2026 无界杯赛题 C

在 LIBERO 仿真中，根据自然语言指令、相机画面和机械臂状态控制 Panda 机械臂。

| 命令参数 `--task` | 操作 | LIBERO 套件 | 默认任务编号 |
| --- | --- | --- | --- |
| `black-bowl` | 从桌面中央抓取黑碗并放到盘子上 | `libero_spatial` | 2 |
| `alphabet-soup` | 将字母汤罐放入篮子 | `libero_object` | 0 |
| `soup-and-sauce` | 将字母汤罐和番茄酱放入篮子 | `libero_10` | 0 |

代码按 LIBERO 的任务名称查找场景。场景映射依据赛题描述和 [LIBERO 官方任务表](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/benchmark/libero_suite_task_map.py)，正式测评以组织方发放的配置为准。

## 安装

使用 64 位 Python 3.8 和 Git。首次安装需要访问 GitHub、PyPI 和 PyTorch 的 CPU 下载源。在仓库根目录运行以下 PowerShell 命令。

```powershell
python --version
python scripts/setup.py
```

如果 `python` 指向其他版本，用 Python 3.8 解释器的完整路径执行 `scripts/setup.py`。安装脚本在项目内创建 `.venv`，将 [LIBERO 官方源码](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) 检出到 `.libero-upstream`，并安装 robosuite 1.4.0、MuJoCo 3.2.3、PyTorch 2.4.1 CPU 版及仿真依赖。安装步骤可重复执行。Windows 使用 GLFW 离屏相机，安装脚本会在虚拟环境内配置 robosuite 的 DLL、渲染后端和日志路径，并处理 MuJoCo 读取中文路径素材的问题。基础仿真使用随源码提供的资产和初始状态，无需下载训练数据或配置模型 API。

Linux 可用 `python3.8 scripts/setup.py` 安装，之后用 `./.venv/bin/python` 运行。检查脚本在 Linux 默认使用 OSMesa 软件渲染，Ubuntu 可用 `sudo apt install libosmesa6` 安装系统库。具备 EGL 驱动的机器可以设置 `MUJOCO_GL=egl`。项目已在本机 Windows 验证。

## 验证仿真

```powershell
.\.venv\Scripts\python.exe -m libero_challenge.smoke
.\.venv\Scripts\python.exe -m libero_challenge.smoke --task black-bowl --init-index 1
```

默认依次加载三个任务的第 0 个官方初始状态，每个场景执行 5 步静止控制，读取环境的成功判定，并检查两路 128×128 RGB 图像、机械臂末端位置与姿态、夹爪状态。每个任务输出一行 JSON。`environment_check: passed` 表示仿真接口通过检查，静止动作下预期 `task_success` 为 `false`。用 `--help` 查看全部参数。

本地运行配置由检查入口生成到 `.libero/config.yaml`。

## 运行抓放策略

```powershell
.\.venv\Scripts\python.exe -m libero_challenge.evaluate
.\.venv\Scripts\python.exe -m libero_challenge.evaluate --episodes 50
.\.venv\Scripts\python.exe -m libero_challenge.evaluate --video
```

第一条命令各跑一个场景，第二条遍历每个场景的 50 个官方初始状态。使用 `--task` 选择单个任务，`--start` 指定起始状态。每轮输出任务是否达成、控制步数、抓取尝试次数和耗时。加 `--video` 会在 `outputs/videos/` 生成各轮 MP4。

策略从自然语言确定抓取顺序，使用固定相机的 RGB-D 画面、相机标定和末端及夹爪反馈。控制器为 `OSC_POSE`，7 维动作包括位置增量、旋转增量和夹爪控制。默认动作上限分别为 220、280、520 步，另有 10 步用于场景稳定。可用 `--max-steps` 覆盖总步数上限。测评使用 `env.check_success()` 判定，策略的输入不读取物体位姿、目标谓词或初始状态索引。

## DeepSeek 视觉定位对照

```powershell
.\.venv\Scripts\python.exe -m libero_challenge.deepseek
```

项目根目录 `.env` 中配置 `DEEPSEEK_API_KEY`。命令会把指定场景的仿真截图和任务指令发送到 DeepSeek 官方 API，用 `deepseek-flash`（DeepSeek V4.1 Flash）返回目标中心的像素坐标。默认三个场景各发一次，可用 `--task` 和 `--init-index` 选择测试样本。本地策略运行无需密钥和网络。

调研、实现和测评记录见 [技术报告](docs/technical-report.md)。

参考 [LIBERO 官方安装与任务示例](https://github.com/Lifelong-Robot-Learning/LIBERO#task) 和 [robosuite Windows 安装说明](https://github.com/ARISE-Initiative/robosuite/blob/master/docs/installation.md#installing-on-windows)。

## 控制层受控研究（补充）

`docs/report/` 另收录一份独立的研究：用读取特权物体位姿的脚本控制器复现三题官方评测协议，
量化控制层（步数模型、增益补偿、夹爪时序、路径拓扑）的改进空间。该研究不调用模型 API，
结果为控制层上界，**不代表本仓库提交策略的正式成绩**。

| 任务 | 官方示例 0.3 速度上限 | 最终配置（受控实验） |
| --- | --- | --- |
| 黑碗上盘 | 2/3，442～458 步 | 3/3，57 / 56 / 57 步 |
| 汤罐入篮 | 3/3，310～318 步 | 3/3，99 / 98 / 98 步 |
| 双物体入篮 | 1/3 | 3/3，184 / 181 / 170 步 |

最终步数为参考步数的 0.19 / 0.33 / 0.30 倍，距自由空间下界 7～10%。

- 报告 PDF / DOCX：[docs/report/control-study.pdf](docs/report/control-study.pdf) · [docs/report/control-study.docx](docs/report/control-study.docx)
- 报告 Markdown 全文与说明：[docs/report/report.md](docs/report/report.md) · [docs/report/README.md](docs/report/README.md)
- 实验脚本：[experiments/](experiments/)（标定、评测、优化、模型拟合）
- 原始数据：[docs/report/data/](docs/report/data/)
