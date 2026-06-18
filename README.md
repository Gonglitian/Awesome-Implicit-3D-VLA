# Awesome-Implicit-3D-VLA [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

> 🧊➡️🤖 **Implicit 3D VLA**: Vision-Language-Action models that take **RGB-only input** but get **3D / geometric knowledge injected *at training time*** — via distillation/alignment from a 3D foundation model, or 3D reconstruction/prediction as an auxiliary task — and need **no depth sensor or point cloud at inference**.

A curated list of papers, code, teachers (3D foundation models), and benchmarks for **train-time 3D supervision of 2D-input VLAs**.

> **Scope.** Following the taxonomy coined by *Spatial Forcing* (ICLR 2026) — **2D VLA** vs **Explicit-3D VLA** (point cloud / depth as *inference input*) vs **Implicit-3D VLA** — this list focuses on the **Implicit-3D** family. Methods that consume 3D *at inference* (PointVLA, DP3, RISE, GeoVLA, …) are listed separately under [Out of Scope](#out-of-scope--explicit-3d-input-vla) for contrast. Pure 3D foundation models (VGGT, DUSt3R, …) are listed as [Teachers](#3d-foundation-models-teachers).

---

## 📋 Table of Contents

- [Taxonomy](#taxonomy)
- [Surveys, Taxonomy & Analysis](#surveys-taxonomy--analysis)
- [A. Representation Alignment / Distillation from a 3D Foundation Model](#a-representation-alignment--distillation-from-a-3d-foundation-model)
- [B. Auxiliary 3D / Depth / 4D Reconstruction & Prediction](#b-auxiliary-3d--depth--4d-reconstruction--prediction)
- [C. Object-Level / Attention / Saliency / Affordance Grounding](#c-object-level--attention--saliency--affordance-grounding)
- [3D Foundation Models (Teachers)](#3d-foundation-models-teachers)
- [Out of Scope — Explicit-3D-Input VLA](#out-of-scope--explicit-3d-input-vla)
- [Benchmarks & Datasets](#benchmarks--datasets)
- [Citation](#citation)
- [Contributing](#contributing)
- [Related Awesome Lists](#related-awesome-lists)
- [License](#license)

---

## Taxonomy

Implicit-3D VLA methods differ along three axes:

- **Where the 3D signal comes from (the teacher / GT)**
  - feed-forward geometry foundation model (VGGT, π³, MoGe, DUSt3R-family) run offline
  - monocular depth predictor (Depth-Anything, MoGe-2)
  - simulator privileged GT (MuJoCo segmentation + depth)
  - object masks / saliency (SAM, VLM) → object-level 3D
- **How 3D is injected at training time**
  - **(A) Representation alignment / distillation** — align VLA hidden states / visual tokens to a frozen 3D teacher (cosine / MSE). *Teacher discarded at inference.*
  - **(B) Auxiliary reconstruction / prediction** — a light head reconstructs/predicts depth, point cloud, 3D Gaussians, or future 3D tracks. *Head discarded at inference.*
- **Granularity of supervision**
  - **whole-scene** (uniform over all visual tokens) — Spatial Forcing, ROCKET, GLaD …
  - **object-level / attention-selective** (focus on the task-relevant object) — ReconVLA, SG-VLA, **AutoFocus-3D** …

> 🔑 **The defining contract:** 3D is *privileged* — available at train time, **withheld at inference**. The deployed policy is RGB-only with zero extra compute.

⭐ = our work.

---

## Surveys, Taxonomy & Analysis

Papers that frame the niche, define the taxonomy, or analyze *why* implicit 3D helps and *whether* benchmarks credit it.

| Paper | Venue | Year | TL;DR | Links |
|-------|-------|------|-------|-------|
| **Spatial Forcing: Implicit Spatial Representation Alignment for VLA** | ICLR | 2026 | Coins the **2D / Explicit-3D / Implicit-3D** VLA taxonomy; aligns VLA visual embeddings to frozen VGGT, SOTA with 3.8× faster training. | [[Paper]](https://arxiv.org/abs/2510.12276) [[Code]](https://github.com/OpenHelix-Team/Spatial-Forcing) |
| Understanding the Impact of Geometric Foundation Models on VLAs | arXiv | 2026 | Linear-probing study quantifying the geometric gap between GR00T-N1.5 and VGGT; compares Early/Late Fusion vs Spatial-Forcing alignment. | [[Paper]](https://arxiv.org/abs/2605.24642) |
| What Are We Actually Benchmarking in Robot Manipulation? | arXiv | 2026 | Audits LIBERO/CALVIN/SimplerEnv/RoboCasa/RoboTwin for shortcut solvability, weak significance, and data-source dependence. | [[Paper]](https://arxiv.org/abs/2606.04233) [[Code]](https://github.com/ripl/ManipulationBenchmarkAudit) |

---

## A. Representation Alignment / Distillation from a 3D Foundation Model

Align the VLA's intermediate visual tokens / hidden states to a **frozen 3D foundation teacher** (cosine / MSE). The projector & teacher are **discarded at inference** → RGB-only, zero overhead.

| Paper | Venue | Year | TL;DR | Links |
|-------|-------|------|-------|-------|
| **Spatial Forcing** | ICLR | 2026 | Aligns VLA intermediate visual embeddings to frozen **VGGT** geometric features; the canonical implicit-3D method. | [[Paper]](https://arxiv.org/abs/2510.12276) [[Code]](https://github.com/OpenHelix-Team/Spatial-Forcing) |
| **ROCKET** | arXiv | 2026 | Residual-oriented **multi-layer** alignment to VGGT via one shared projector + Matryoshka sparse activation; ~4% compute matches SF's 98.5% LIBERO. | [[Paper]](https://arxiv.org/abs/2602.17951) [[Code]](https://github.com/CASE-Lab-UMD/ROCKET-VLA) |
| **3DThinkVLA** | arXiv | 2026 | 3D-thinking-guided co-training distills VGGT geometry + online spatial reasoning into latents; LIBERO **98.7** (> SF). | [[Paper]](https://arxiv.org/abs/2606.04436) |
| **VEGA** | arXiv | 2026 | Grounds the VLA visual-encoder output to DINOv2-FiT3D 3D-aware features via a lightweight cosine-loss projector discarded at inference. | [[Paper]](https://arxiv.org/abs/2605.10485) |
| **GLaD** (Geometric Latent Distillation) | arXiv | 2025 | Distills frozen VGGT features into LLM hidden states of visual tokens during pretraining; LIBERO 94.1 (> UniVLA). | [[Paper]](https://arxiv.org/abs/2512.09619) |
| **PokeVLA** | arXiv | 2026 | Pocket-sized 1.22B VLA with multi-view segmentation + train-only VGGT geometry alignment; rivals 7B models, zero inference overhead. | [[Paper]](https://arxiv.org/abs/2604.20834) [[Code]](https://github.com/getterupper/PokeVLA) |
| **LingBot-VLA** | arXiv | 2026 | 20k-hour real-data VLA with optional learnable-query depth distillation aligning visual tokens to **MoGe-2** depth tokens. | [[Paper]](https://arxiv.org/abs/2601.18692) [[Code]](https://github.com/robbyant/lingbot-vla) |
| **DepthVLA** | arXiv | 2025 | Mixture-of-transformers (VLM + depth transformer + action expert) with shared attention; depth **predicted** (not sensed), RGB-only inference. | [[Paper]](https://arxiv.org/abs/2510.13375) |

---

## B. Auxiliary 3D / Depth / 4D Reconstruction & Prediction

A lightweight head **reconstructs or predicts** depth / point cloud / 3D Gaussians / future 3D tracks as a train-time auxiliary task; the head is **discarded at inference**.

| Paper | Venue | Year | TL;DR | Links |
|-------|-------|------|-------|-------|
| **GaussianDream** | arXiv | 2026 | Feed-forward 3D-Gaussian world-model prefix supervised by RGB/depth/scene-flow; all aux heads discarded at inference (LIBERO **98.4**). | [[Paper]](https://arxiv.org/abs/2605.20752) [[Code]](https://github.com/TuojingAI/GaussianDream) |
| **StemVLA** | arXiv | 2026 | Forecasts structured 3D future geometry + 4D history via a video-geometry transformer as auxiliary; SOTA on CALVIN ABC→D. | [[Paper]](https://arxiv.org/abs/2602.23721) |
| **Pri4R** | arXiv | 2026 | Lightweight head predicts 3D point tracks from **privileged 4D** data; zero inference overhead (+10% LIBERO-Long, +40% RoboCasa). | [[Paper]](https://arxiv.org/abs/2603.01549) [[Project]](https://jiiiisoo.github.io/Pri4R/) |
| **WAM4D** | arXiv | 2026 | World-action model adds lightweight **spatial register tokens** as train-time future-depth readouts; register branch removed for RGB-only inference. | [[Paper]](https://arxiv.org/abs/2606.14048) |
| **ELAN4D** | arXiv | 2026 | Plug-and-play branch predicts robot-keypoint 4D trajectories via a gradient-isolated track decoder; decoder discarded at inference. | [[Paper]](https://arxiv.org/abs/2605.30484) |
| **DreamVLA** | NeurIPS | 2025 | Predicts compact future world knowledge (dynamic regions, depth, DINOv2/SAM semantics) as train-time auxiliary; diffusion-transformer action head. | [[Paper]](https://arxiv.org/abs/2507.04447) [[Code]](https://github.com/Zhangwenyao1/DreamVLA) |
| **QDepth-VLA** | arXiv | 2025 | Auxiliary depth expert predicts **VQ-VAE-quantized depth tokens** during training; no extra sensors at inference. | [[Paper]](https://arxiv.org/abs/2510.14836) [[Code]](https://github.com/ucasmichael/QDepth-VLA) |

---

## C. Object-Level / Attention / Saliency / Affordance Grounding

Methods that **focus the 3D / spatial supervision on the task-relevant object** (rather than uniformly over the whole scene) — via attention, saliency, masks, or affordance. **This is where our work lives.**

| Paper | Venue | Year | TL;DR | Links |
|-------|-------|------|-------|-------|
| ⭐ **AutoFocus-3D** *(ours)* | in submission | 2026 | **Attention/saliency-guided, object-level 3D point-cloud reconstruction** as a train-time auxiliary task — reconstructs only the *target object* (vs SF's whole-scene alignment); RGB-only, discarded at inference. | *(coming soon)* |
| ⭐ **AutoFocus-IL** *(ours)* | ICRA | 2026 | VLM auto-generates temporal **saliency maps over key objects** to regularize behavior-cloning attention; no human gaze / annotation. (Our 2D pipeline that AutoFocus-3D extends to 3D.) | [[Paper]](https://arxiv.org/abs/2511.18617) [[Code]](https://github.com/autofocus-il/autofocus-il) [[Project]](https://autofocus-il.github.io/) |
| **ReconVLA** | arXiv | 2025 | Implicit grounding: a diffusion transformer reconstructs the **gaze region** of the target object to steer VLA attention; decoder discarded at inference. | [[Paper]](https://arxiv.org/abs/2508.10333) [[Code]](https://github.com/OpenHelix-Team/ReconVLA) |
| **FocusVLA** | arXiv | 2026 | **Focus Attention** (cross-attention patch pruning + channel gating) keeps only task-relevant visual tokens; 0.5B LIBERO SOTA, 5× faster. | [[Paper]](https://arxiv.org/abs/2603.28740) |
| **AVA-VLA** | CVPR | 2026 | Active Visual Attention soft-weights task-relevant visual tokens via a recurrent belief state over history; SOTA on LIBERO & CALVIN. | [[Paper]](https://arxiv.org/abs/2511.18960) [[Code]](https://github.com/LiAuto-DSR/AVA-VLA) |
| **GuidedVLA** | RSS | 2026 | ControlNet-style branch specializes action-decoder heads: object head aligned to target masks + skill & depth heads; RGB-only inference. | [[Paper]](https://arxiv.org/abs/2605.12369) [[Code]](https://github.com/GuidedVLA/GuidedVLA) |
| **AffordanceVLA** | arXiv | 2026 | Which/Where/How2Act structured **affordance** as train-time intermediate supervision on a MoT π0 backbone; LIBERO 95.8, CALVIN ABC→D 4.33. | [[Paper]](https://arxiv.org/abs/2606.06155) [[Code]](https://github.com/Skywalker-yqz/AffordanceVLA) |
| **Afford-VLA** | arXiv | 2026 | Internalizes task-conditioned affordance: learnable tokens decode target interaction-region masks that directly condition actions. | [[Paper]](https://arxiv.org/abs/2605.24203) |

---

## 3D Foundation Models (Teachers)

Feed-forward geometry models that **supply the 3D signal** for the methods above (run offline / frozen). Not VLAs themselves.

| Model | Venue | Year | Output | Links |
|-------|-------|------|--------|-------|
| **VGGT** | CVPR (Best Paper) | 2025 | Camera + depth + point maps + 3D tracks from 1–N RGB views in <1s. The default teacher. | [[Paper]](https://arxiv.org/abs/2503.11651) [[Code]](https://github.com/facebookresearch/vggt) |
| **π³ (Pi3)** | ICLR | 2026 | Reference-frame-free, permutation-equivariant poses + scale-invariant point maps; robust to input order. | [[Paper]](https://arxiv.org/abs/2507.13347) [[Code]](https://github.com/yyfz/Pi3) |
| **MoGe** | CVPR (Oral) | 2025 | Monocular affine-invariant point maps from one open-domain RGB image. | [[Paper]](https://arxiv.org/abs/2410.19115) [[Code]](https://github.com/microsoft/MoGe) |
| **MoGe-2** | arXiv | 2025 | Adds **metric scale**, sharper detail, normals, lower latency — ideal for single-camera object point clouds. | [[Paper]](https://arxiv.org/abs/2507.02546) [[Code]](https://github.com/microsoft/MoGe) |
| **Robo3R** | arXiv | 2026 | Manipulation-ready feed-forward reconstruction giving metric geometry in the **robot frame** from RGB. | [[Paper]](https://arxiv.org/abs/2602.10101) [[Code]](https://github.com/InternRobotics/Robo3R) |
| **SAM 3D Objects** | arXiv | 2025 | Single-image generative **per-object** 3D shape+texture+layout under occlusion/clutter — clean object-level GT. | [[Paper]](https://arxiv.org/abs/2511.16624) [[Code]](https://github.com/facebookresearch/sam-3d-objects) |
| **4DLangVGGT** | arXiv | 2025 | Frozen StreamVGGT + a Semantic Bridging Decoder → feed-forward **open-vocabulary 4D semantic fields** (language-queryable object-level 3D). | [[Paper]](https://arxiv.org/abs/2512.05060) [[Code]](https://github.com/hustvl/4DLangVGGT) |
| **DUSt3R** | CVPR | 2024 | Aligned pointmaps from 2 uncalibrated RGB images in one pass. The pointmap-regression progenitor. | [[Paper]](https://arxiv.org/abs/2312.14132) [[Code]](https://github.com/naver/dust3r) |
| **MASt3R** | ECCV | 2024 | DUSt3R + dense local-feature matching head + metric pointmaps. | [[Paper]](https://arxiv.org/abs/2406.09756) [[Code]](https://github.com/naver/mast3r) |
| **MUSt3R** | CVPR | 2025 | Symmetric multi-view DUSt3R with memory; all views in a common frame, SLAM-scale. | [[Paper]](https://arxiv.org/abs/2503.01661) [[Code]](https://github.com/naver/must3r) |
| **Fast3R** | CVPR | 2025 | 1000+ RGB images in one forward pass via random positional indices; no iterative alignment. | [[Paper]](https://arxiv.org/abs/2501.13928) [[Code]](https://github.com/facebookresearch/fast3r) |
| **CUT3R** | CVPR | 2025 | Stateful recurrent model emitting metric pointmaps online for streams / unordered photos. | [[Paper]](https://arxiv.org/abs/2501.12387) [[Code]](https://github.com/CUT3R/CUT3R) |
| **Spann3R** | 3DV | 2025 | External spatial memory over DUSt3R → globally-aligned per-image pointmaps online at 50+ fps. | [[Paper]](https://arxiv.org/abs/2408.16061) [[Code]](https://github.com/HengyiWang/spann3r) |
| **SAM2Point** | arXiv | 2024 | Treats 3D as multi-directional videos so SAM 2 does training-free promptable 3D segmentation. | [[Paper]](https://arxiv.org/abs/2408.16768) [[Code]](https://github.com/ZiyuGuo99/SAM2Point) |
| **Point-SAM** | ICLR | 2025 | Native promptable 3D point-cloud segmentation, distilling 2D SAM into a 3D model. | [[Paper]](https://arxiv.org/abs/2406.17741) [[Code]](https://github.com/zyc00/Point-SAM) |

---

## Out of Scope — Explicit-3D-Input VLA

⚠️ Listed **for contrast only**: these need depth / point cloud **as input at inference** (the *Explicit-3D VLA* class). They are *not* implicit-3D and are out of this list's scope, but are the closest neighbors.

| Paper | Venue | Year | 3D Input at Inference | Links |
|-------|-------|------|-----------------------|-------|
| Any3D-VLA | ICML | 2026 | Lifts RGB→point cloud (sensor or monocular depth) and fuses into 2D patches | [[Paper]](https://arxiv.org/abs/2602.00807) [[Code]](https://github.com/XianzheFan/Any3D-VLA) |
| GeoVLA | arXiv | 2025 | Depth → point cloud via Point Embedding Net + 3D action expert | [[Paper]](https://arxiv.org/abs/2508.09071) [[Code]](https://github.com/linsun449/GeoVLA) |
| 3D-CAVLA | CVPRW | 2025 | Depth-aware 3D context fused into OpenVLA | [[Paper]](https://arxiv.org/abs/2505.05800) [[Code]](https://github.com/vineet2104/3dcavla) |
| PointVLA | RA-L | 2025 | Point-cloud residual features injected into a frozen 2D VLA | [[Paper]](https://arxiv.org/abs/2503.07511) |
| RISE | IROS | 2024 | Single-view point cloud → sparse 3D encoder → action | [[Paper]](https://arxiv.org/abs/2404.12281) [[Code]](https://github.com/rise-policy/rise) |
| DP3 (3D Diffusion Policy) | RSS | 2024 | Sparse point cloud → MLP encoder → diffusion policy | [[Paper]](https://arxiv.org/abs/2403.03954) [[Code]](https://github.com/YanjieZe/3D-Diffusion-Policy) |

---

## Benchmarks & Datasets

| Benchmark | Venue | Year | Focus | Links |
|-----------|-------|------|-------|-------|
| **LIBERO** | NeurIPS D&B | 2023 | Lifelong manipulation; 130 language-conditioned tabletop tasks + teleop demos (the de-facto implicit-3D-VLA testbed). | [[Paper]](https://arxiv.org/abs/2306.03310) [[Code]](https://github.com/Lifelong-Robot-Learning/LIBERO) |
| **LIBERO-Plus** | arXiv | 2025 | Robustness diagnostic over 7 perturbation dimensions; VLAs collapse 95%→<30%. | [[Paper]](https://arxiv.org/abs/2510.13626) [[Code]](https://github.com/sylvestf/LIBERO-plus) |
| **LIBERO-PRO** | arXiv | 2025 | Perturbs objects/states/instructions/env; 90%+ scores collapse to ~0% under fair eval. | [[Paper]](https://arxiv.org/abs/2510.03827) [[Code]](https://github.com/Zxy-MLlab/LIBERO-PRO) |
| **CALVIN** | RA-L | 2022 | Long-horizon, language-conditioned, closed-loop continuous control with generalization splits. | [[Paper]](https://arxiv.org/abs/2112.03227) [[Code]](https://github.com/mees/calvin) |
| **SimplerEnv** | CoRL | 2024 | Real-to-sim eval for real-world policies (Google Robot, WidowX+Bridge). | [[Paper]](https://arxiv.org/abs/2405.05941) [[Code]](https://github.com/simpler-env/SimplerEnv) |
| **RoboTwin** | CVPR (Highlight) | 2025 | Dual-arm benchmark; digital-twin scenes from RGB + LLM code-gen for expert data. | [[Paper]](https://arxiv.org/abs/2504.13059) [[Code]](https://github.com/RoboTwin-Platform/RoboTwin) |
| **RoboCasa** | RSS | 2024 | Large-scale kitchen sim for generalist mobile manipulation; 100 tasks, MimicGen demos. | [[Paper]](https://arxiv.org/abs/2406.02523) [[Code]](https://github.com/robocasa/robocasa) |
| **ManiSkill** | NeurIPS D&B | 2021 | Generalizable manipulation skills on SAPIEN; GPU-parallel ManiSkill3. | [[Paper]](https://arxiv.org/abs/2107.14483) [[Code]](https://github.com/haosulab/ManiSkill) |

---

## Citation

If this list helps your research, please consider starring ⭐ the repo and citing our work:

```bibtex
@inproceedings{gong2026autofocusil,
  title     = {AutoFocus-IL: VLM-based Saliency Maps for Data-Efficient Visual Imitation Learning without Extra Human Annotations},
  author    = {Gong, Litian and Bahrani, Fatemeh and Zhou, Yutai and Banayeeanzade, Amin and Li, Jiachen and Biyik, Erdem},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2026}
}
```

---

## Contributing

Contributions welcome! Please open a PR or issue to add/fix a paper. Keep entries in the format:

```
| Paper Title | Venue | Year | One-line TL;DR | [[Paper]](url) [[Code]](url) [[Project]](url) |
```

Guidelines: (1) the method must be **RGB-only at inference** to go in sections A/B/C (explicit-3D-input → *Out of Scope*); (2) prefer the **official** repo/project; (3) keep the TL;DR to one line on the *3D signal + how it's injected*; (4) sort newest/strongest first.

---

## Related Awesome Lists

- [Awesome-VLA-Robotics](https://github.com/Jiaaqiliu/Awesome-VLA-Robotics) — broad VLA-in-robotics list
- [Awesome-Memory-for-Robotics](https://github.com/Everloom-129/Awesome-Memory-for-Robotics) — memory for robotics (format inspiration for this list)
- [Awesome-Spatial-Intelligence-in-VLM](https://github.com/mll-lab-nu/Awesome-Spatial-Intelligence-in-VLM) — spatial reasoning in VLMs (perception side)

---

## License

[![CC0](https://licensebuttons.net/p/zero/1.0/88x31.png)](https://creativecommons.org/publicdomain/zero/1.0/) — released under CC0 (public domain).
