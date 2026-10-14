# over|yonder Espalier-2.1

over|yonder Espalier-2.1 is a high fidelity, game ready 3D asset pipeline running on a 16 GB consumer GPU (RTX 5070 Ti) from a single reference image.

Earlier image to 3D methods tried to embed geometry and surface texture within the same latent space pass, resulting in mushy blurry voxel surface textures and noisy geometry. Espalier-2.1 decouples the geometry reconstruction and surface appearance from the multi-view projection painting:

1. Cutout: remove subject from background in the reference image with RMBG-2.0.
2. Precision Neural Shape: compute a watertight 3D occupancy field with Tencent's [Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1), with 100 steps of flow matching and 512 octree resolution, then near surface decode with FlashVDM.
3. Dense Surface Extraction: compute a manifold triangular surface using GPU Dual Marching Cubes (DMC via `diso`).
4. Refinement: refine the dense surface with [Hi3D v1.0](https://github.com/hi3d-official/Hi3Dv1.0), using a 1024 sparse grid, against the reference image.
5. Decimation & Repair: remove duplicate geometry, fill, and decimate the refined mesh down to a production budget of 56k faces with CuMesh.
6. UV Unwrapping: parameterize and pack the clean UV charts into a standard 0-1 texture atlas with CuMesh and `xatlas`.
7. Base PBR Albedo: bake the base PBR material (color, roughness, metallic) into a seamless 4096x4096 atlas, by repurposing Microsoft's [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) as a shape-conditioned voxel texturing engine.
8. 15-Camera Projection Painting: project the model using 8 orbit views at 15°, 4 elevated views at 50°, and 3 underside views at -50°. The same saved cameras are used for both GPU rendering and projection painting. This step is broken up into 3 phases: (a) Painting: the model is repainted for each view against the reference; (b) Upscaling: each painting is upscaled with Real-ESRGAN (2× by default) so you have more pixels per texel in the atlas to work with for projection; (c) Projection: all upscaled views are projected onto the 4096 atlas in one pass with the resident Vulkan baker, with cosine-to-the-tenth weighting and BC7 encoding. The mesh, UVs and base PBR material are preserved.
9. Restore Detail: the painted model is displaced on a subdivided copy onto the refined dense surface, on the same atlas, for Nanite, so every painted texel stays in place.

Each stage is an isolated child process, so CUDA contexts, model weights and allocations are fully reclaimed by the OS before moving on to the next stage.

![Microsoft's published catapult (top) and Espalier-2.1's output with progressive detail painting (bottom), rendered from the same cameras](docs/catapult-comparison.jpg)

Top row is from the GLB posted on the Microsoft TRELLIS.2 project page. Bottom row is from GPT-image painting and a 2× upscaled 8192-pixel albedo from the same input image with wood grain, iron hardware, rivets, and torsion rope:

![The same patch of both catapults from a 3072-pixel render](docs/catapult-closeup.jpg)

## Detail Painting

The detail pass uses multi-view projection painting on the 4096 texture atlas:

- **Codex GPT-Image (`--paint gpt`, default)**: Uses the Codex endpoint from the ChatGPT plan (via local `~/.codex/auth.json`).
- **Offline Local (`--paint flux`)**: Uses [FLUX.3 [klein]](https://github.com/black-forest-labs/flux-3-image-klein), with sequential model offloading to fit locally on a 16 GB GPU.
- **Base PBR Only (`--paint none`)**: Skips the detail paint pass and outputs the base TRELLIS.2 PBR texture.

We've found in testing that local FLUX and Qwen inpainting don't respect reference colours well, so we use API inpainting by default.

New cameras are fitted with the lens, moved to keep the same aspect ratio with the object outline at 92% canvas width, and compared against the input render on size, position and shape of the object outline. If a view is missing or fails, the saved camera is fitted the same way, re-rendered and re-painted up to 3 times (taking the best). Failed paints stay in `workdir/attempts/`, with `paint-check.json` recording their results beside them so they are not repeated on a resume, and the reused `--cameras` file is rewritten to stay paired with the paints. `--paintings` is taken at face value and not checked.

GPT paints one view at a time, with at least 10 seconds between request starts. Transient HTTP errors (400, 408, 409, 429 and 5xx) and connection errors are retried up to 5 times with backoff and jitter. Server `Retry-After` is respected; authentication and quota-exhausted errors abort the run. Completed paints are reused on resume. FLUX expands pending captions in one prompt-model process, then paints pending views in one separate image-model process (loading each model once per batch).

The detail pass uses the Real-ESRGAN SDK (with x4plus weights) on 512px tiles (16px padding) with fp16 inference. Native 4× output is downsampled to 2× for paintings. It applies 2× upscaling on camera paints before projection by default (the baked atlas size stays 4096×4096; use `--upscale 4` for native 4× paintings or `--upscale 0` to bake the original paintings).

If you add `--texel-density-map`, a TOML summary of the texel density map and `<model>-texel-density.png` are created alongside the output GLB. This texel density map compares the texels of the resulting atlas texture to the pixels of the highest-resolution visible source images, taking occlusion and the baker's grazing cutoff into account. A blue value corresponds to 0.5 texels per source pixel, cyan to 1, green to 2, yellow to 4, orange to 8, red to 16 or more texels. Grey represents the baker's 4-texel gutter, black is outside the padded atlas charts and magenta is without suitable camera views. The summary distinguishes between UV space occupied by the source images, the gutter and unused space; density percentiles are given. The texel density measures the projection of source images, not the distance to the camera in the game.

The base atlas is, by default, graded (brightness, contrast, RGB) to match the cutout before being fed to the painter, and it is again graded to match the painted images before being baked. This matching is calibrated using corresponding areas of the foreground with equal weighting per camera view; the source images and the approved model are not altered. If you don't want this to happen, use `--no-base-colour-match`. A model is rendered (with studio lighting) to the paint cameras with `tools/render_studio.py` so that texture quality can be evaluated as it will appear after lighting. The original base atlas, the graded version of it, and the fitted gain/offset for the respective channels are saved in the bake folder.

If the baker doesn't find a suitable painted area on the surface, the base color atlas is used (not overwritten with transparent pixels nor an empty black painting canvas, and underlying RGB values behind transparent pixels are stripped before upscaling and compression for the input texture). If you use `--base-model`, its geometry, UV layout and stored/implied normals are used. If you have an export that has the same positions, indices and UVs but is missing the normals, use `--base-material TRELLIS.glb`; this is verified before painting starts. The settings and texture maps of the verified base model are then copied to the output. If the texture stage of the base model is attached, the input mesh is not regenerated and is used instead.

The asset is always exported clean to `<output>/model.glb` (or the path to the `.glb` if given as a command-line argument).

### Painting base

The painting surface is used as a reference for placing the surface details; the reference image is used for the look of them.

- **TRELLIS textured render (default):** Use this for objects which have rotational or mirror symmetry and might have ambiguous sides. The texture already there gives cues for the appearance which helps with placing and avoiding duplication of e.g. eyes on the backside of a head.
- **Normals render:** Use this for objects without such symmetry ambiguity for which the painting would be helped by closer matching to the fine surface details already there in the mesh. Normals are about surface orientation and relief without carrying over the colors or painted features from the base texture.

Choose the painting base with `--paint-base trellis` or `--paint-base normals`. TRELLIS is the default.

## Memory

Tested on NVIDIA GeForce RTX 5070 Ti (16GB VRAM) while running the benchmark catapult:

| Stage | Technology | Peak VRAM | Time |
| --- | --- | --- | --- |
| 1. Cutout | RMBG-2.0 | 2.4 GiB | 3s |
| 2. Shape Generation | Hunyuan3D-2.1 (100 steps, octree 512, FlashVDM decode) | 7.0 GiB | 78-95s |
| 3. Surface Extraction | GPU Dual Marching Cubes (`diso`) | 4.2 GiB | 14s |
| 4. Refinement | Hi3D v1.0 at 1024, one model on the GPU per phase | 4.5 GiB | 191s |
| 5. Mesh Reduction | CuMesh cleaning & decimation (56k faces) | 3.8 GiB | 6s |
| 6. UV Unwrapping | CuMesh xatlas UV packing | 2.1 GiB | 5s |
| 7. Base PBR Texture | TRELLIS.2 shape-conditioned voxels (4096²) | 11.9 GiB | 45s |
| 8. Detail Painting | 15-view resident Vulkan baker | | |
| 9. Restore Detail | Subdivision displaced onto the dense surface (865k faces) | 0.2 GiB | 16s |

The max VRAM is never used up across models since every step is run in a separate child process.

## Installing

Espalier-2.1 needs Linux, an NVIDIA GPU with at least 16 GB VRAM, CUDA toolkit 12.8 or higher with compatible GCC, `git`, [`uv`](https://docs.astral.sh/uv/), Rust/Cargo, `pkg-config` and development packages for Vulkan, `libpng` and `nlohmann-json`. The painting inputs are rendered with `nvdiffrast`, and only the separate tools for rendering the documentation use Blender.

```sh
git clone https://github.com/overyonder/espalier
cd espalier
./install.sh
```

The install.sh script clones TRELLIS.2, CuMesh, FlexGEMM, nvdiffrast, nvdiffrec and Hunyuan3D-2.1 at pinned commits, applies memory-optimisation patches, and compiles the CUDA extensions to the .venv.

To install the optional local FLUX.3 [klein] weights and pipeline:
```sh
./install.sh --flux
```

FLUX is installed in a separate Python environment because it has different dependencies from the geometry and texturing models. Download its NVFP4 weights and prompt-upsampler weights from the README in the pinned checkout for FLUX. Put `RealESRGAN_x4plus.pth` into `src/Hunyuan3D-2.1/hy3dpaint/ckpt/` or set `REALESRGAN_WEIGHTS` to its path.

### Hugging Face Access

Two models used in the pipeline require accepting terms on Hugging Face:
- [DINOv3 ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
- [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0)

Run hf auth login once to log in. If your input image already has an alpha channel, use --no-rembg to avoid RMBG-2.0.

## Running

```sh
# Default pipeline with Codex GPT-image detail painting
./espalier input.png out/

# With local FLUX.3 detail painting
./espalier input.png out/ --paint flux

# Paint camera-space normals instead of the TRELLIS texture
./espalier input.png out/ --paint-base normals

# Resume completed stages and paintings
./espalier input.png out/ --resume

# Repaint an existing model while preserving its geometry and UVs
./espalier reference.png out/ --base-model base.glb

# Output directly to a specific GLB file
./espalier input.png path/to/model.glb

# Base geometry and PBR texture only (skip detail painting)
./espalier input.png out/ --paint none
```

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--paint` | `gpt` | Detail painter: `gpt` (Codex endpoint), `flux` (local FLUX.3 [klein]), or `none` |
| `--faces` | `56000` | Target triangle count for simplified geometry |
| `--texture` | `4096` | Texture atlas resolution (width and height) |
| `--seed` | `12345` | Random seed for shape generation |
| `--steps` | `100` | Hunyuan3D-2.1 flow matching diffusion steps |
| `--octree` | `512` | Hunyuan3D-2.1 occupancy field resolution |
| `--refine` | `1024` | Hi3D v1.0 sparse grid resolution for the dense surface: `512`, `1024`, `1536`, or `0` to disable |
| `--no-rembg` | off | Skip RMBG-2.0 (input image must already have an alpha channel) |
| `--dinov3` | Meta repo | Alternative Hugging Face repo for DINOv3 |
| `--upscale` | `2` | Real-ESRGAN camera-painting super-resolution before baking: `2` doubles each dimension, `4` quadruples it, `0` disables it; the atlas stays 4096² |
| `--texel-density-map` | off | Write a density PNG and TOML occupancy summary after the painted model is complete |
| `--prompt-file` | prompts/progressive_paint.txt | Path to custom detail repainting prompt |
| `--paint-base` | `trellis` | Painting input: `trellis` textured render or `normals` render |
| `--base-material` | none | Painting/fallback material with matching positions, indices and UVs; output material stays with `--base-model` |
| `--base-model` | unset | Repaint an existing textured GLB, skipping shape and base-texture generation |
| `--cameras` | unset | Reuse exact saved camera transforms, lens and image resolution |
| `--paintings` | unset | Bake a saved directory of camera-named PNG paintings; requires `--cameras` |
| `--painting-output` | unset | Reuse and complete camera-named paintings in this directory; requires `--cameras`; use `--paintings` for a complete read-only set |
| `--work-dir` | automatic | Separate intermediate directory for this output |
| `--batch` | unset | Generate base models (stages 1-7) from a table of image and work directory, loading each stage's models once; replaces the positional arguments |
| `--resume` | off | Reuse completed generation stages and paintings in the output work directory |

Every stage runs in `.venv`, or the interpreter `ESPALIER_PYTHON` names, FLUX aside. `ESPALIER_REFINE_MODEL` names a local weights directory for offline use. `stages/4_refine.py --phase` runs one phase at a time, so that each can hold its own GPU reservation. Existing installations can be reused through `ESPALIER_SHAPE_ROOT`, `ESPALIER_TRELLIS_ROOT` and `ESPALIER_FLUX_ROOT`. Set `ESPALIER_SHAPE_PYTHON`, `ESPALIER_TEXTURE_PYTHON` and `ESPALIER_FLUX_PYTHON` to their environment interpreters. Upscaling uses `ESPALIER_UPSCALE_PYTHON`, falling back to the shape interpreter and then the texture interpreter. Its environment needs BasicSR 1.4.2 and Real-ESRGAN 0.3.0. The default roots are the corresponding checkouts under `src/`; shape and texture stages otherwise use Espalier's environment.

## Image generation

`python3 tools/chatgpt_image.py PROMPT_FILE OUT.png [IMAGE ...] [--size WxH]` generates or edits images through the same paced ChatGPT client used by GPT painting. Input images are supplied in attachment order. It uses the Codex login; image requests, TLS handling and retries have one implementation in `tools/chatgpt_image.py`.

On NixOS, source `tools/nixos-environment.sh` once before a CLI run or batch.

## Licence

Espalier-2.1 is licensed under MIT-SLOP, MIT with an automated-use condition; see [LICENSE](LICENSE).
TRELLIS.2, its weights, CuMesh, FlexGEMM, and Hunyuan3D-2.1 are MIT licensed.
DINOv3 and RMBG-2.0 have their own respective upstream licences.
