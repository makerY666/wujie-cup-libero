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

本地运行配置由检查入口生成到 `.libero/config.yaml`。后续策略可沿用 `libero_challenge/smoke.py` 中的场景查找、初始化和 `env.step(action)` 调用。当前使用 `OSC_POSE` 控制器，动作包含位置增量、旋转增量和夹爪控制，共 7 维。正式提交需补齐策略或智能体代码、技术报告与实际测评结果。技术报告需说明方案、实现和运行方法，分析实验效果及不足，并列出引用与团队分工。

参考 [LIBERO 官方安装与任务示例](https://github.com/Lifelong-Robot-Learning/LIBERO#task) 和 [robosuite Windows 安装说明](https://github.com/ARISE-Initiative/robosuite/blob/master/docs/installation.md#installing-on-windows)。
