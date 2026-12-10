# 慧眼巧手 · 2026 无界杯赛题 C

[![CI](https://github.com/makerY666/wujie-cup-libero/actions/workflows/ci.yml/badge.svg)](https://github.com/makerY666/wujie-cup-libero/actions/workflows/ci.yml)

在 LIBERO 仿真中，根据自然语言指令、相机画面和机械臂状态控制 Panda 机械臂。

| 命令参数 `--task` | 操作 | LIBERO 套件 | 默认任务编号 |
| --- | --- | --- | --- |
| `black-bowl` | 从桌面中央抓取黑碗并放到盘子上 | `libero_spatial` | 2 |
| `alphabet-soup` | 将字母汤罐放入篮子 | `libero_object` | 0 |
| `soup-and-sauce` | 将字母汤罐和番茄酱放入篮子 | `libero_10` | 0 |

代码按 LIBERO 的任务名称查找场景。场景映射依据赛题描述和 [LIBERO 官方任务表](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/benchmark/libero_suite_task_map.py)，正式测评以组织方发放的配置为准。

## 自动化验证

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/verify_release.py
```

31 项测试覆盖指令解析、双路 JPEG 合约、几何、最终连续达成计分、模型回退和发布包隔离加载；
发布校验核对 ZIP、报告与全部冻结日志的哈希和统计。CI 在 Ubuntu/Windows、Python 3.8/3.11 上运行。
详见 [自动化验证说明](docs/validation.md) 与 [发布 manifest](docs/submission/release-manifest.json)。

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

## 双路 JPEG 策略与打包

```powershell
.\.venv\Scripts\python.exe -m libero_challenge.smoke --agent-check
.\.venv\Scripts\python.exe -m scripts.package_agent --output outputs/agent-generalization-v3.zip
.\.venv\Scripts\python.exe -m libero_challenge.evaluate --package outputs/agent-generalization-v3.zip --group language
.\.venv\Scripts\python.exe -m libero_challenge.evaluate --package outputs/agent-generalization-v3.zip --group generalization --start 45 --seed 709 --episodes 3
.\.venv\Scripts\python.exe -m libero_challenge.evaluate --package outputs/agent-generalization-v3.zip --group robustness --start 45 --seed 709 --episodes 3
```

泛化 v3 的提交包可在仓库下载。[参赛 ZIP](outputs/agent-generalization-v3.zip) · [技术报告](docs/submission/wujie-v3-technical-report.pdf) · [技术学习与答辩指导](docs/submission/wujie-v3-defense-guide.pdf)

`docs/submission/` 同目录提供可编辑的 Word 版。本地归档包 `outputs/agent.zip` 对应上一版材料。

ZIP 根目录是 `agent.py` 和 `config.json`，附参赛模块、RGB 模板和官方 `model_api.py`。本地策略依赖 Python、NumPy 和 Pillow，模型配置留空时可离线运行。打包脚本对文本源码统一为 LF、使用固定 ZIP 时间戳；同一环境下构建字节一致，跨平台校验解压内容一致（压缩字节可能随 zlib 版本不同）。`scripts/verify_release.py` 会核对发布哈希、包内源码、报告和冻结日志。[官方开发包](https://uestcai.top/api/markdown-assets/fad01de7-8bec-4de9-85ad-72495f7625ce)

策略接收官方的两路正向 128×128 JPEG 与本体状态，外部相机搜索、腕部确认和几何定位，逐步输出七维 `OSC_POSE` 动作。参赛策略不调用仿真器，不读深度、分割、物体真值、奖励或目标谓词。公开 RGB 模板用 `python -m scripts.calibrate_rgb` 离线生成：从固定的公开训练状态 9、13 裁剪物体外观并记录尺寸、相机参数，对应脚本和标注不进 ZIP；正式运行不读训练状态或物品布局。

Windows 默认按公开练习包的状态 0/1/2 与种子 42/43/44 运行。验证已打包版本时，从题面下载开发包，解压到 `outputs/official-starter`，或用 `--kit` 指定目录。可在 Windows 直接运行官方加载器与练习脚本：

```powershell
.\.venv\Scripts\python.exe -m scripts.practice_windows --package outputs/agent-generalization-v3.zip --output outputs/gen-v3-practice
```

官方录像需要 `ffmpeg`。可将 `ffmpeg.exe` 放到 `PATH`，或给本地虚拟环境安装 `imageio-ffmpeg`；这不是提交依赖。

在 Linux 官方镜像中复跑时，将 `outputs/agent-generalization-v3.zip` 放到解压的官方开发包目录，再从该目录运行以下命令。使用新输出目录。有模型密钥时，移除 `--network none`，加 `-e UESTC_MODEL_API_KEY -e UESTC_MODEL_NAME` 从父进程读取密钥和模型名。

```powershell
docker run --rm --init --platform linux/amd64 --cpus 4 --memory 5g --network none -v "${PWD}:/workspace" --entrypoint python docker.io/streetartist/uestc-libero-controller -u /workspace/practice.py --package /workspace/agent-generalization-v3.zip --scenes /workspace/practice-scenes.json --output /workspace/practice-output
```

模型只在规则理解或识别不确定时解析技能和图像区域，不输出动作；正式测评走组织方注入的代理。每题最多尝试 12 次，整轮最多 60 次，单次等待上限 20 秒。无密钥或回复异常时保持本地恢复逻辑。

本地评测用 `--task`、`--start`、`--seed`、`--episodes` 选择用例，JSONL 逐局记录达成步数、效率分及无效动作，`--video` 生成双视角 MP4。`generalization` 覆盖改写、换布局、换容器、堆叠、推拉和开关抽屉。`robustness` 增加参照物选碗、另一种堆叠顺序、客厅布局、不同柜型和连续开关抽屉。`language` 用同一公开任务的中英文改写测试空间关系与操作顺序。RGB-D 实验使用 `--backend rgbd --start 0 --episodes 50` 复现。

当前提交包在 Windows 官方练习中分别用 83、99、163 步完成公开三题。控制推导、对照日志及泛化复测见 [双路 JPEG 验证记录](docs/jpeg-validation.md)。官方 Linux 镜像和真实模型调用仍待复测。

## DeepSeek 视觉定位对照

```powershell
.\.venv\Scripts\python.exe -m libero_challenge.deepseek
```

项目根目录 `.env` 中配置 `DEEPSEEK_API_KEY`。命令会把指定场景的仿真截图和任务指令发送到 DeepSeek 官方 API，用 `deepseek-flash`（DeepSeek V4.1 Flash）返回目标中心的像素坐标。默认三个场景各发一次，可用 `--task` 和 `--init-index` 选择测试样本。本地策略运行无需密钥和网络。

早期 RGB-D 实现与独立模型定位对照见 [原型技术报告](docs/technical-report.md)。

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
