# Licensing, Provenance & Attribution

## 1. Release contents

- General-purpose multilingual text-encoder distillation weights (`v1_quad_bf16.pt`, 16-layer rank-48 LoRA adapter and residual sentence connector in pure BF16, 92.37 MB).
- Four-language regression verification anchors (`v1_quad_golden_anchors.npz`).
- Standalone inference, fail-closed verification, and non-invasive multi-prompt utility scripts (`kimodo_nemotron_encoder.py`, `multiprompt_v12.py`, `example_infer.py`, `test_multiprompt_v12.py`).

The runtime obtains the Nemotron backbone and frozen Kimodo motion model from their upstream repositories.

## 2. Code and adapter provenance

- The inference and test scripts use [Apache-2.0](LICENSE). Text normalization and multi-prompt generation adapt NVIDIA Kimodo code, copyright © 2026 NVIDIA CORPORATION & AFFILIATES. The multi-prompt work also references the Apache-2.0 NVIDIA Kimodo Python component distributed with Unreal Engine 5.9, with modifications by Epic Games, Inc. (2026). [NVIDIA Kimodo source](https://github.com/nv-tlabs/kimodo/tree/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954)
- The BF16 checkpoint contains the LoRA and connector trained on LLM2Vec teacher embeddings for use with the Nemotron student and frozen Kimodo. See the upstream terms below for model use and redistribution.

## 3. Upstream Dependencies & Required Attributions

Obtain the base weights from their official sources and follow the corresponding model terms.

1. **NVIDIA `Nemotron-3-Embed-1B-BF16` (Student Backbone)**
   - Hugging Face repo: `nvidia/Nemotron-3-Embed-1B-BF16`
   - Pinned revision: `c0c9fea93ea424587517f2c59e20db9f1d6bf615`
   - [OpenMDW-1.1 and NVIDIA copyright notice](LICENSE.NVIDIA-OPENMDW-1.1)
2. **NVIDIA `Kimodo-SOMA-RP-v1.2` (Frozen Downstream Motion Diffusion Model)**
   - Codebase: Apache-2.0 (`nv-tlabs/kimodo`)
   - Model weights follow the [official Kimodo model terms](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2).
3. **Teacher Embeddings (`LLM2Vec-Llama-3-8B-Instruct`)**
   - **Built with Meta Llama 3.** The teacher uses [McGill-NLP's LLM2Vec](https://github.com/McGill-NLP/llm2vec) and Meta Llama 3. [Meta Llama 3 Community License](LICENSE.Meta-Llama-3)
   - Meta Llama 3 is licensed under the Meta Llama 3 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
4. **Multilingual Text Augmentation (`Hy-MT2-7B`)**
   - Translated general-motion prompts into Chinese, Japanese and Korean for alignment with frozen English teacher embeddings.
