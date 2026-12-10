# 自动化验证与发布完整性

本页记录不依赖 LIBERO、PyTorch、GPU 或模型 API 的验证层。完整仿真实验仍按
[双路 JPEG 验证记录](jpeg-validation.md) 运行；CI 负责保证接口、计分、模型回退、打包和发布证据不回归。

## 一键运行

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/verify_release.py
```

CI 在 Ubuntu 与 Windows、Python 3.8 与 3.11 上运行同一组测试，并单独校验冻结发布包。
工作流见 [`.github/workflows/ci.yml`](../.github/workflows/ci.yml)。

## 测试覆盖

| 文件 | 覆盖内容 |
| --- | --- |
| `tests/test_instructions.py` | 三题公开指令、中英文空间关系、顺序抽屉指令、禁止动作、未知指令、模型技能/区域 schema |
| `tests/test_jpeg_contract.py` | 双路 JPEG 编解码、128×128 限制、坏图/非 JPEG/缺相机、位姿与四元数校验、七维动作边界 |
| `tests/test_geometry.py` | 四元数乘法与旋转误差、相机投影/反投影、双视角三角化、腕部相机外参 |
| `tests/test_scoring.py` | 目标失效立即清分、重新达成从最后一段连续区间计时、效率分 0.5B/B/1.5B 边界、双目标权重 |
| `tests/test_model_fallback.py` | 无密钥离线、每题/整轮调用预算、reset 语义、坏回复 fail-closed、缺图不消耗预算 |
| `tests/test_package.py` | 确定性打包、允许列表、发布 ZIP 与源码一致、路径/大小限制、隔离进程仅用公开输入加载 Agent |

当前共 **31 项测试**。测试只依赖 NumPy 与 Pillow：CI 在 Python 3.8 下使用 NumPy 1.22.4 / Pillow 10.4.0，在 Python 3.11 下使用 NumPy 1.26.4 / Pillow 11.3.0。

## 计分规则独立化

`libero_challenge/scoring.py` 把“最终连续达成”规则从评测循环中抽出来：

- 目标在任一步变为 false，立即清零已有达成步；
- 再次变为 true 时，从新的连续区间起点计时；
- 完成分与效率分按目标数均分，效率分使用 `clip(1.5 - T/B, 0, 1)`。

`jpeg_evaluation.py` 与测试共用该实现，避免报告公式和评测代码各写一套。

## 发布包复现

`scripts/package_agent.py` 现在对文本源码统一换行符为 LF，再写入固定时间戳的 ZIP；
`rgb_templates.npz` 保持二进制原样。这样 Windows (`CRLF`) 与 Linux (`LF`) 检出的仓库
解压后的内容一致。同一 Python/zlib 环境下构建字节一致；跨平台 DEFLATE 压缩字节可能不同，
因此发布文件的 SHA-256 以 manifest 为准，CI 同时校验包内内容与源码一致。

发布包校验会检查：

1. SHA-256 与 `docs/submission/release-manifest.json` 一致；
2. ZIP 文件列表、顺序与 `scripts/package_agent.py` 的允许列表一致；
3. 每个打包文件与当前源码逐字节一致（文本经 LF 归一化）；
4. `config.json` 的 `model` 三个字段为空，ZIP 不含 `.env`、日志、测试或输出目录；
5. 20 MiB / 256 文件 / 64 MiB 解压限制；
6. 报告 PDF/DOCX 的哈希与大小；
7. 官方练习、回归、留出集与语言日志的成功数、步数、无效动作和模型调用数与 manifest 一致。

Manifest 由 `python scripts/verify_release.py --write-manifest` 生成，正常验证不要传该参数。

## 当前冻结证据

| 证据组 | 成功 | 无效动作 | 模型调用 |
| --- | ---: | ---: | ---: |
| Windows 官方练习 | 3/3 | 0 | 0 |
| 泛化回归 | 24/24 | 0 | 0 |
| 布局回归 | 24/24 | 0 | 0 |
| 泛化留出集 | 8/8 | 0 | 0 |
| 布局留出集 | 8/8 | 0 | 0 |
| 语言留出集 | 5/5 | 0 | 0 |

这些数字只对应冻结 v3 包和记录中的用例，不推断私有题或未见场景。

## 本次加强后的本地复核

- Python 3.8 与 3.11：31 项测试全部通过；
- 内置 `--agent-check`：JPEG 合约、安全恢复、模型限额、双视角几何、消歧与伺服反馈全部通过；
- 真实 LIBERO 环境加载：三题均通过；
- 使用当前源码复跑官方练习：83 / 99 / 163 步，三题均成功、0 无效动作、自动分 100；
- 发布包重建：SHA-256 仍为 `44367a24ed571955147edadb7679c14b5d78806d2e34cac02009256661f2eeec`。
