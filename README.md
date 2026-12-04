<div align="center">

# Llama 3-distilled Kimodo Nemotron Quad

**Four-language text-to-motion and multi-prompt stitching for NVIDIA Kimodo-SOMA-RP-v1.2**

**Full-GPU generation at 3.44 GiB peak reserved VRAM** on an RTX 4070 Ti SUPER. NVIDIA estimates **about 17 GB** for the original all-GPU pipeline. [Upstream VRAM guide](https://github.com/nv-tlabs/kimodo/blob/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954/README.md#L76)

**[Download v1.0-quad](https://github.com/MzyYuan/kimodo-nemotron-1b/releases/download/v1.0-quad/kimodo-nemotron-1b-v1.0-quad.zip)** · [English](README-en.md) · [简体中文](README-zh.md) · [Model card](README-en.md#model-card)

![Four matched-noise clips showing one vertical jump followed by a stop](assets/demo_quad_4lang.gif)

General48 vertical jump and stop (`G24`) · EN / 中文 / 日本語 / 한국어 · matched initial noise (seed 37)

</div>

| Text encoder parameter memory | BF16 adapter | 120-frame generation |
| :---: | :---: | :---: |
| **≈14.1 → 2.30 GiB (≈84% lower)** | **92.37 MB** | **0.959 s** |

The original encoder figure is a checkpoint estimate. Quad's parameter footprint comes from the loaded encoder. The Windows runtime test used 120 frames and 20 DDIM steps with text encoding, denoising and motion post-processing in one process. The full run took 7.23 s with models in the local cache. [Measurement details](README-en.md#gpu-memory)

## Mix languages in one sequence

Walk forward and stop from a Chinese instruction, then raise the right hand and wave from a Korean instruction. The timeline shows where the prompt changes.

![Three steps and a stop followed by a right-hand wave, with Chinese and Korean segment labels](assets/demo_multiprompt_zh_ko.gif)

## Put a waypoint at a segment boundary

The same five-waypoint `Root2D` turn is shown twice with seed 83. Enabling `lookahead_1f` gives the preceding segment access to the waypoint at frame 120. The seam speed peaks at **4.52 m/s** on the left and **0.68 m/s** on the right.

![The same Root2D turn with and without one-frame lookahead, with a root-speed plot](assets/demo_boundary_lookahead.gif)

## Try the demo

Extract the [release ZIP](https://github.com/MzyYuan/kimodo-nemotron-1b/releases/download/v1.0-quad/kimodo-nemotron-1b-v1.0-quad.zip), follow the [Windows setup](README-en.md#verified-windows-setup), and run the following command in the extracted directory.

```powershell
& $releasePython example_infer.py --prompts "一个人向前走三步，然后停下。" "그다음 오른손을 들어 흔든다." --frames 60 60 --steps 20 --seed 83 --post-process --save-npz demo_zh_ko.npz
```

## Evaluation

| General48 | English | Chinese | Japanese | Korean |
| --- | ---: | ---: | ---: | ---: |
| Quad | 55/96 | 55/96 | 54/96 | 52/96 |
| Llama 3 8B (LLM2Vec) | 55/96 | — | — | — |

`v1.0-quad` is a research preview. The model card includes the paired 95% intervals, temporal scores and sealed representation benchmarks. [English model card](README-en.md#model-card) · [中文模型卡](README-zh.md#模型卡)

Built with Meta Llama 3 · [Licensing and attribution](LICENSE_AND_ATTRIBUTION.md) · [v1.0-quad archive checksums](https://github.com/MzyYuan/kimodo-nemotron-1b/blob/v1.0-quad/SHA256SUMS.txt)
