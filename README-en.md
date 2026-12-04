# Llama 3-distilled Kimodo Nemotron Quad

[Project home](https://github.com/MzyYuan/kimodo-nemotron-1b) · **English** · [简体中文](README-zh.md) · **[Download v1.0-quad](https://github.com/MzyYuan/kimodo-nemotron-1b/releases/download/v1.0-quad/kimodo-nemotron-1b-v1.0-quad.zip)**

**v1.0-quad · Four-language research preview**

**3.44 GiB peak reserved VRAM** for full-GPU text-to-motion on an RTX 4070 Ti SUPER. NVIDIA estimates **about 17 GB** for the original all-GPU pipeline. [Upstream VRAM guide](https://github.com/nv-tlabs/kimodo/blob/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954/README.md#L76)

A 92.37 MB BF16 text adapter for frozen NVIDIA Kimodo-SOMA-RP-v1.2. It maps English, Chinese, Japanese and Korean prompts to Kimodo's `[B, 1, 4096]` text condition. The package includes single-process inference, multi-prompt stitching and SOMA77/SOMA30 export.

Built with Meta Llama 3 · Kimodo's LLM2Vec encoder provided offline teacher embeddings. Inference loads the Nemotron embedding backbone and Kimodo's motion model.

![One vertical jump followed by a stop in English, Chinese, Japanese and Korean](assets/demo_quad_4lang.gif)

General48 `G24` with matched initial noise (seed 37). All four clips show one jump and a stop, with takeoff detected at frame 23.

## GPU memory

| Scope | Original Kimodo (LLM2Vec Llama 3 8B) | Quad (Nemotron 1B) |
| --- | ---: | ---: |
| Text encoder parameter memory | ≈14.1 GiB, checkpoint estimate | **2.30 GiB**, measured (≈84% lower) |
| Text encoder alone, peak VRAM | — | 2.34 GiB allocated / **2.36 GiB reserved**, measured |
| Full-GPU motion generation | ~17 GB, NVIDIA estimate | 3.42 GiB allocated / **3.44 GiB reserved**, measured |

The original estimate counts the BF16 Llama embedding backbone and LLM2Vec adapter weights. The Quad parameter figure sums the CUDA parameter tensors with their runtime dtypes. The encoder-only peak covers loading, the four-language anchor check and encoding one English prompt. Both Quad tests used an RTX 4070 Ti SUPER on Windows. The end-to-end run generated 120 frames in 20 DDIM steps with text encoding, denoising and motion post-processing in one process.

## Quickstart

Download and extract the full package from [the release ZIP](https://github.com/MzyYuan/kimodo-nemotron-1b/releases/download/v1.0-quad/kimodo-nemotron-1b-v1.0-quad.zip). Run the commands below from the extracted directory that contains `README-en.md` and `v1_quad_bf16.pt`.

### Verified Windows setup

| Component | Verified version |
| --- | --- |
| Python | 3.12.8, Windows x64 |
| PyTorch | 2.9.1+cu130 |
| Kimodo | 1.0.0, commit `e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954` |
| Transformers / Tokenizers | 5.23.0 / 0.23.3 |
| NumPy / SciPy | 2.5.5 / 1.18.1 |
| Hugging Face Hub | 1.33.0 |
| Hydra Core / OmegaConf | 1.3.8 / 2.3.1 |
| MotionCorrection build | MSVC 19.51, pybind11 3.1.0, Eigen 3.4.0 |

Install Git, CMake, and Visual Studio 2026 Build Tools with **Desktop development with C++** and a Windows SDK. Use an x64 Developer PowerShell so CMake can find MSVC. The pinned Kimodo build finds pybind11 through `CMAKE_PREFIX_PATH` and fetches Eigen 3.4.0 from GitLab when it needs a copy. The CUDA wheel needs a compatible NVIDIA driver.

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

The [runtime requirements](requirements.txt) apply after the upstream install has built MotionCorrection and resolved its dependencies. Kimodo 1.0.0 pins Transformers 5.1.0 in its metadata. The final command reports that single version conflict and exits with code 1 in the verified environment. The adapter uses Transformers 5.23.0 and checks four reference vectors at load time.

### Generate and verify

The first run downloads the pinned `nvidia/Nemotron-3-Embed-1B-BF16` backbone and loads `Kimodo-SOMA-RP-v1.2` through Kimodo's model loader. Set `KIMODO_NEMOTRON_BACKBONE` to an existing local backbone directory for offline use. For offline motion-model loading, supply a cached Kimodo checkpoint through `CHECKPOINT_DIR`.

```powershell
& $releasePython test_multiprompt_v12.py
& $releasePython example_infer.py --prompts "一个人向前走三步，然后停下。" "그다음 오른손을 들어 흔든다." --frames 60 60 --steps 20 --seed 83 --post-process --save-npz demo_zh_ko.npz
```

In the clean Windows run, the four language anchors matched the reference vectors. The self-tests covered missing, corrupted and non-finite anchors, single- and multi-prompt post-processing, Root2D constraints and SOMA30 export. The 120-frame benchmark took **0.959 s** for generation and **7.23 s** including loading from cache.

### Python API

![Chinese walking prompt followed by a Korean right-hand wave](assets/demo_multiprompt_zh_ko.gif)

The two-part example uses Chinese for the walk and stop, then Korean for the right-hand wave. The clip shows seed 83 with 120 frames and 20 DDIM steps.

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

## Model Card

### General48 motion evaluation

Each language used the same 48 prompts and two matched noise seeds (37 and 83), 100 DDIM steps and CFG `[2.0, 2.0]`. The fixed kinematic scorer graded the full instructions. The paired 95% intervals use 10,000 bootstrap resamples of the 48 source families, keeping both seeds of each prompt together.

| Encoder | Language | Overall | Non-temporal | Temporal | Difference vs Llama (pp) | Paired 95% CI (pp) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Llama 3 8B (LLM2Vec) | EN | 55/96 | 43/72 | 12/24 | — | — |
| Quad | EN | 55/96 | 45/72 | 10/24 | +0.00 | [−5.21, +5.21] |
| Quad | ZH | 55/96 | 46/72 | 9/24 | +0.00 | [−7.29, +8.33] |
| Quad | JA | 54/96 | 44/72 | 10/24 | −1.04 | [−9.38, +7.29] |
| Quad | KO | 52/96 | 43/72 | 9/24 | −3.12 | [−10.42, +5.21] |

<details>
<summary>Action categories and representation benchmarks</summary>

| Encoder | Language | Locomotion & turns | Pose & jump | Upper body & laterality | Sequential & simultaneous |
| --- | --- | ---: | ---: | ---: | ---: |
| Llama 3 8B (LLM2Vec) | EN | 13/24 | 11/24 | 19/24 | 12/24 |
| Quad | EN | 13/24 | 11/24 | 21/24 | 10/24 |
| Quad | ZH | 13/24 | 13/24 | 20/24 | 9/24 |
| Quad | JA | 13/24 | 14/24 | 17/24 | 10/24 |
| Quad | KO | 13/24 | 11/24 | 19/24 | 9/24 |

The earlier `v1_base` scored 53/54/53/47 out of 96 in EN/ZH/JA/KO. Quad's largest gain was in Korean, where the temporal score rose from 3/24 to 9/24. With the pre-set −5 pp non-inferiority margin against Llama, all four comparisons were inconclusive. Quad and Llama shared 35–38 failures per language.

### Sealed representation benchmark

Cosine and relative L2 compare student embeddings against frozen English teacher embeddings. The clean subset excludes 7 English overlaps. The 95% intervals use 2,000 family-clustered bootstrap draws.

| Clean split | `n` | Cosine (95% CI) | Relative L2 | Norm ratio | Root / Body L2 | Cosine < 0.90 | 0.95 threshold |
| --- | ---: | --- | ---: | ---: | --- | ---: | --- |
| English | 8,670 | 0.96050 [0.95885, 0.96201] | 0.25983 | 0.9765 | 0.2290 / 0.3027 | 5.97% | Passed |
| Paired English | 1,000 | 0.96022 [0.95763, 0.96274] | 0.26088 | 0.9765 | 0.2296 / 0.3040 | 6.20% | Passed |
| Chinese | 1,000 | 0.94068 [0.93770, 0.94351] | 0.32431 | 0.9751 | 0.3133 / 0.3974 | 13.80% | Below threshold |

Synthetic contrasts · EN/ZH cosine 0.97349 / 0.95635, accuracy 85.71% / 85.71%, margin 0.0538 / 0.0514, body L2 0.2415 / 0.3439.

### Additional representation benchmarks

| Suite | `n` | EN cosine (`W_body`) | ZH cosine (`W_body`) | JA cosine (`W_body`) | KO cosine (`W_body`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official Val | 2,117 | 0.97556 (0.9691) | 0.95815 (0.9395) | — | — |
| HML3D-497 | 497 | 0.96297 (0.9522) | 0.94255 (0.9090) | 0.94334 (0.9096) | 0.94189 (0.9067) |
| General48 | 48 | 0.97618 (0.9703) | 0.95648 (0.9294) | 0.95950 (0.9366) | 0.95785 (0.9323) |
| OOV40 | 40 | 0.86959 (0.8514) | 0.83252 (0.7798) | 0.83829 (0.7963) | 0.81803 (0.7509) |

The largest measured cosine delta between BF16 and FP32 exports was 0.00005 across the evaluated suites.

</details>

### Architecture and training

```mermaid
flowchart LR
    A["Text prompt"] --> B["Nemotron 1B + LoRA"] --> C["4096-dimensional condition"] --> D["Kimodo v1.2"] --> E["SOMA77 / SOMA30"]
```

- **Backbone** · `nvidia/Nemotron-3-Embed-1B-BF16` at `c0c9fea93ea424587517f2c59e20db9f1d6bf615`. The 1.14B backbone uses a `query: ` prefix, mean pooling and L2 normalization to produce 2,048-dimensional vectors.
- **Adapter** · Rank-48 LoRA on the top 16 layers and a residual connector (`2048 → 4096` plus `2048 → 512 → 4096`). The connector outputs a zero vector for empty CFG inputs.
- **Training** · 159,586 general motion captions (EN 59,538, ZH 59,132, JA 20,458, KO 20,458). The objective combines `L_dn(4096) + 0.8 L_dn(W_root) + 1.2 L_dn(W_body)`.
- **Scope** · General human motion in EN/ZH/JA/KO. The release uses the frozen Kimodo denoiser and publishes the text adaptation and inference utilities.

## Multi-prompt motion

![Side-by-side five-waypoint Root2D turns, showing a smaller speed peak with one-frame lookahead](assets/demo_boundary_lookahead.gif)

In the illustrated turn (seed 83), the seam speed peaks at **4.52 m/s** with lookahead off and **0.68 m/s** with it on.

`multiprompt_v12.py` applies post-processing once after stitching. In the controlled ablation, seam speeds above 2 m/s dropped from **30/42 to 5/42** when switching from per-segment to post-stitch processing. With a waypoint on the boundary, `lookahead_1f` lets the preceding segment see that constraint. In the six D07 clips, seam spikes dropped from **5/6 to 0/6**, and the maximum speed dropped from **6.53 to 0.80 m/s**. On D10–D12, turn completion rose from **9/18 to 15/18** using lookahead, and reached **16/18** with shared transition sampling.

The default `share_transition=False` is the evaluated pure-text setting. Root2D callers can opt into shared transition sampling, using `percentage_transition_override=0.10` as the tested setting. SOMA77's relaxed hand rest pose can shift fingertip end positions by about 1.7–5.5 cm relative to the SOMA30 view.

## Release files

| File | Purpose |
| --- | --- |
| `v1_quad_bf16.pt` | Frozen BF16 LoRA and connector |
| `v1_quad_golden_anchors.npz` | Four reference embeddings |
| `kimodo_nemotron_encoder.py` | Encoder loader and startup checks |
| `multiprompt_v12.py` | Multi-prompt inference, post-processing and SOMA30 |
| `example_infer.py`, `test_multiprompt_v12.py` | CLI and self-tests |
| `requirements.txt` | Verified runtime versions |
| [`SHA256SUMS.txt`](https://github.com/MzyYuan/kimodo-nemotron-1b/blob/v1.0-quad/SHA256SUMS.txt) | File digests for the v1.0-quad ZIP |

The adapter and four-language anchors ship in the complete release bundle. The base models come from their upstream sources. See [licensing and attribution](LICENSE_AND_ATTRIBUTION.md).
