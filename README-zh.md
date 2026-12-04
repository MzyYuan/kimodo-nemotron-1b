# Llama 3-distilled Kimodo Nemotron Quad

[项目首页](https://github.com/MzyYuan/kimodo-nemotron-1b) · [English](README-en.md) · **简体中文** · **[下载 v1.0-quad](https://github.com/MzyYuan/kimodo-nemotron-1b/releases/download/v1.0-quad/kimodo-nemotron-1b-v1.0-quad.zip)**

**v1.0-quad · 四语研究预览版**

**全 GPU 动作生成实测峰值显存 3.44 GiB**（RTX 4070 Ti SUPER，PyTorch 保留显存）。NVIDIA 对原版全 GPU 流程的估算约为 **17 GB**。 [上游显存说明](https://github.com/nv-tlabs/kimodo/blob/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954/README.md#L76)

本项目为冻结的 NVIDIA Kimodo-SOMA-RP-v1.2 提供 92.37 MB 的 BF16 文本适配权重，支持英、中、日、韩四语输入，输出 Kimodo 使用的 `[B, 1, 4096]` 文本条件。发布包包括单进程推理、多段动作拼接及 SOMA77/SOMA30 导出。

教师监督来自 Kimodo 原版 LLM2Vec 编码器的离线嵌入。推理加载 Nemotron 文本骨干和 Kimodo 动作模型。详见 [许可与归属](LICENSE_AND_ATTRIBUTION.md)。

![英、中、日、韩四语原地跳一次再停住的动作对照](assets/demo_quad_4lang.gif)

General48 原地单跳 `G24`，四语使用相同初始噪声，种子为 37。四段动作均完成单跳后停住，检测到的起跳时刻都是第 23 帧。

## 显存占用

| 范围 | 原版 Kimodo（LLM2Vec Llama 3 8B） | Quad（Nemotron 1B） |
| --- | ---: | ---: |
| 文本编码器参数占用 | 约 14.1 GiB，按检查点估算 | **实测 2.30 GiB**（减少约 84%） |
| 文本编码器单独运行的峰值显存 | — | 实测 2.34 GiB 已分配，**2.36 GiB 保留** |
| 全 GPU 动作生成 | 约 17 GB，NVIDIA 估算 | **实测 3.44 GiB 保留**，3.42 GiB 已分配 |

原版估算计入 BF16 Llama 编码骨干和 LLM2Vec 适配器，Quad 参数占用按加载后 CUDA 参数张量的实际精度统计。编码器峰值测量包括加载、四语锚点校验和一条英文提示编码。两项 Quad 测试均在 Windows 和 RTX 4070 Ti SUPER 上完成。整套推理以 20 步 DDIM 生成 120 帧，文本编码、去噪和动作后处理在同一进程运行。

## 快速开始

从 [发布包 ZIP](https://github.com/MzyYuan/kimodo-nemotron-1b/releases/download/v1.0-quad/kimodo-nemotron-1b-v1.0-quad.zip) 下载完整发布包并解压，在包含 `README-zh.md` 和 `v1_quad_bf16.pt` 的目录内执行以下命令。

### Windows 实测环境

| 组件 | 实测版本 |
| --- | --- |
| Python | 3.12.8, Windows x64 |
| PyTorch | 2.9.1+cu130 |
| Kimodo | 1.0.0, commit `e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954` |
| Transformers / Tokenizers | 5.23.0 / 0.23.3 |
| NumPy / SciPy | 2.5.5 / 1.18.1 |
| Hugging Face Hub | 1.33.0 |
| Hydra Core / OmegaConf | 1.3.8 / 2.3.1 |
| MotionCorrection 编译 | MSVC 19.51、pybind11 3.1.0、Eigen 3.4.0 |

安装 Git、CMake 和 Visual Studio 2026 Build Tools，勾选 **使用 C++ 的桌面开发** 和 Windows SDK。用 x64 Developer PowerShell 执行安装，以便 CMake 找到 MSVC。锁定的 Kimodo 构建通过 `CMAKE_PREFIX_PATH` 找到 pybind11，需要时从 GitLab 下载 Eigen 3.4.0。CUDA 版 PyTorch 需要兼容的 NVIDIA 驱动。

```powershell
py -3.12 -m venv .venv
$releasePython = ".\.venv\Scripts\python.exe"
& $releasePython -m pip install "torch==2.9.1+cu130" --index-url https://download.pytorch.org/whl/cu130
& $releasePython -m pip install "pybind11==3.1.0"
$env:CMAKE_GENERATOR = "Visual Studio 18 2026"
$env:CMAKE_PREFIX_PATH = (& $releasePython -m pybind11 --cmakedir).Trim()
& $releasePython -m pip install "git+https://github.com/nv-tlabs/kimodo.git@e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954"
& $releasePython -m pip install --no-deps -r requirements.txt
& $releasePython -m pip check
```

[运行依赖清单](requirements.txt) 在上游 Kimodo 编译 MotionCorrection 和解析依赖后应用。Kimodo 1.0.0 的元数据固定了 Transformers 5.1.0，因此实测环境中的最后一条命令会报告这一个版本冲突，退出码为 1。本适配器使用 Transformers 5.23.0，加载时校验四语参考向量。

### 生成与自检

首次运行会下载锁定版本的 `nvidia/Nemotron-3-Embed-1B-BF16`，并通过 Kimodo 的加载器取得 `Kimodo-SOMA-RP-v1.2`。离线运行可通过 `KIMODO_NEMOTRON_BACKBONE` 指定本地文本骨干，再通过 `CHECKPOINT_DIR` 指定 Kimodo 动作权重的缓存目录。

```powershell
& $releasePython test_multiprompt_v12.py
& $releasePython example_infer.py --prompts "一个人向前走三步，然后停下。" "그다음 오른손을 들어 흔든다." --frames 60 60 --steps 20 --seed 83 --post-process --save-npz demo_zh_ko.npz
```

在干净 Windows 环境中，四语锚点与参考向量一致。自检覆盖锚点缺失、损坏及非有限值，以及单段和多段后处理、Root2D 约束和 SOMA30 导出。120 帧基准测试的生成耗时为 **0.959 秒**，含缓存加载总耗时为 **7.23 秒**。

### Python 接口

![先按中文指令前走并停下，再按韩文指令挥右手](assets/demo_multiprompt_zh_ko.gif)

第一段用中文指示前走和停步，第二段用韩文指示挥右手。演示使用种子 83，生成 120 帧，采样 20 步。

```python
from kimodo.model.load_model import load_model
from kimodo_nemotron_encoder import load_kimodo_nemotron_encoder
from multiprompt_v12 import output_to_soma30, patch_kimodo_model

encoder, info = load_kimodo_nemotron_encoder(device="cuda:0")
model = load_model("Kimodo-SOMA-RP-v1.2", device="cuda:0", text_encoder=encoder)
patch_kimodo_model(model)

motion = model(
    ["一个人向前走三步，然后停下。", "그다음 오른손을 들어 흔든다."],
    num_frames=[60, 60],
    multi_prompt=True,
    num_transition_frames=10,
    num_denoising_steps=20,
    post_processing=True,
    return_numpy=True,
)
motion_soma30 = output_to_soma30(model, motion)
```

## 模型卡

### General48 动作评测

每种语言使用同一批 48 条指令、相同的两组初始噪声（种子 37、83）、100 步 DDIM 和 CFG `[2.0, 2.0]`。固定的运动学评分器按整句要求判分。配对 95% 区间通过对 48 个来源家族抽样 10,000 次获得，每题的两个种子一同抽取。

| 编码器 | 语言 | 总分 | 非时序 | 时序 | 相对 Llama（百分点） | 配对 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Llama 3 8B (LLM2Vec) | EN | 55/96 | 43/72 | 12/24 | — | — |
| Quad | EN | 55/96 | 45/72 | 10/24 | +0.00 | [−5.21, +5.21] |
| Quad | ZH | 55/96 | 46/72 | 9/24 | +0.00 | [−7.29, +8.33] |
| Quad | JA | 54/96 | 44/72 | 10/24 | −1.04 | [−9.38, +7.29] |
| Quad | KO | 52/96 | 43/72 | 9/24 | −3.12 | [−10.42, +5.21] |

<details>
<summary>展开动作分项与表征评测</summary>

| 编码器 | 语言 | 移动与转向 | 姿势与跳跃 | 上肢与侧别 | 顺序与同时 |
| --- | --- | ---: | ---: | ---: | ---: |
| Llama 3 8B (LLM2Vec) | EN | 13/24 | 11/24 | 19/24 | 12/24 |
| Quad | EN | 13/24 | 11/24 | 21/24 | 10/24 |
| Quad | ZH | 13/24 | 13/24 | 20/24 | 9/24 |
| Quad | JA | 13/24 | 14/24 | 17/24 | 10/24 |
| Quad | KO | 13/24 | 11/24 | 19/24 | 9/24 |

旧版 `v1_base` 的英、中、日、韩总分依次为 53、54、53、47/96。Quad 的最大增益来自韩语，时序子项从 3/24 提升至 9/24。按预设的 −5 个百分点非劣效界值，四语相对 Llama 的结果均为证据不足。各语种与教师共同失败 35–38 段。

### 官方封存表征评测

余弦和相对 L2 衡量学生向量与冻结英文教师向量的差异。净集排除了 7 条重叠的英文样本。95% 区间使用 2,000 次家族聚类 bootstrap。

| 净集 | `n` | 余弦（95% 区间） | 相对 L2 | 范数比 | Root / Body L2 | 低于 0.90 | 0.95 阈值 |
| --- | ---: | --- | ---: | ---: | --- | ---: | --- |
| 英文 | 8,670 | 0.96050 [0.95885, 0.96201] | 0.25983 | 0.9765 | 0.2290 / 0.3027 | 5.97% | 通过 |
| 同源英文 | 1,000 | 0.96022 [0.95763, 0.96274] | 0.26088 | 0.9765 | 0.2296 / 0.3040 | 6.20% | 通过 |
| 中文 | 1,000 | 0.94068 [0.93770, 0.94351] | 0.32431 | 0.9751 | 0.3133 / 0.3974 | 13.80% | 低于阈值 |

合成反义对照的英／中余弦为 0.97349／0.95635，准确率为 85.71%／85.71%，对比间隔为 0.0538／0.0514，body 相对 L2 为 0.2415／0.3439。

### 其他表征基准

| 基准 | `n` | EN cosine (`W_body`) | ZH cosine (`W_body`) | JA cosine (`W_body`) | KO cosine (`W_body`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official Val | 2,117 | 0.97556 (0.9691) | 0.95815 (0.9395) | — | — |
| HML3D-497 | 497 | 0.96297 (0.9522) | 0.94255 (0.9090) | 0.94334 (0.9096) | 0.94189 (0.9067) |
| General48 | 48 | 0.97618 (0.9703) | 0.95648 (0.9294) | 0.95950 (0.9366) | 0.95785 (0.9323) |
| OOV40 | 40 | 0.86959 (0.8514) | 0.83252 (0.7798) | 0.83829 (0.7963) | 0.81803 (0.7509) |

在上述评测中，BF16 和 FP32 导出的最大余弦差为 0.00005。

</details>

### 架构与训练

```mermaid
flowchart LR
    A["文本指令"] --> B["Nemotron 1B 与 LoRA"] --> C["4096 维文本条件"] --> D["Kimodo v1.2"] --> E["SOMA77 / SOMA30"]
```

- **骨干**使用 `nvidia/Nemotron-3-Embed-1B-BF16`，固定 revision 为 `c0c9fea93ea424587517f2c59e20db9f1d6bf615`。1.14B 骨干采用 `query: ` 前缀、均值池化和 L2 归一化，输出 2,048 维向量。
- **适配器**在顶层 16 层使用 rank-48 LoRA。残差连接器由 `2048 → 4096` 和 `2048 → 512 → 4096` 两条支路组成，空文本在 CFG 无条件分支输出零向量。
- **训练**使用 159,586 条通用动作文本，其中英语 59,538、中文 59,132、日语 20,458、韩语 20,458。训练目标为 `L_dn(4096) + 0.8 L_dn(W_root) + 1.2 L_dn(W_body)`。
- **范围**覆盖英、中、日、韩四语通用人体动作。生成使用冻结的 Kimodo 去噪器，发布内容包括文本适配权重及推理工具。

## 多段动作推理

![同一路径在关闭和开启一帧前瞻时的折返动作与根速度曲线](assets/demo_boundary_lookahead.gif)

图中两侧使用同样的五个 `Root2D` 路点和种子 83。左侧关闭前瞻时接缝峰值为 **4.52 m/s**，右侧开启后为 **0.68 m/s**。

多段模块在拼接后统一后处理。在受控消融中，拼接处速度超过 2 m/s 的样本从 **30/42 降到 5/42**。当约束正好位于分段边界时，`lookahead_1f` 让前一段也能看到该路点。D07 的 6 段样本中，速度尖峰从 **5/6 降到 0/6**，峰值从 **6.53 降到 0.80 m/s**。D10–D12 转身完成数从 **9/18 升到 15/18**，叠加共享过渡采样后达到 **16/18**。

`share_transition=False` 是经评测采用的纯文本设置。Root2D 轨迹可按需启用共享过渡采样，实测设置为 `percentage_transition_override=0.10`。SOMA77 的放松手部姿势会让指尖末端位置相对 SOMA30 视图偏移约 1.7–5.5 cm。

## 发布文件

| 文件 | 用途 |
| --- | --- |
| `v1_quad_bf16.pt` | 冻结的 BF16 LoRA 与连接器 |
| `v1_quad_golden_anchors.npz` | 四语参考向量 |
| `kimodo_nemotron_encoder.py` | 编码器加载与启动校验 |
| `multiprompt_v12.py` | 多段推理、后处理和 SOMA30 |
| `example_infer.py`, `test_multiprompt_v12.py` | 命令行示例与自检 |
| `requirements.txt` | 实测运行版本 |
| [`SHA256SUMS.txt`](https://github.com/MzyYuan/kimodo-nemotron-1b/blob/v1.0-quad/SHA256SUMS.txt) | v1.0-quad ZIP 的文件校验值 |

完整发布包内含适配权重和四语参考向量。基础模型由上游提供。详见[许可与归属](LICENSE_AND_ATTRIBUTION.md)。
