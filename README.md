# vsvovr

[VOVR](https://github.com/PolyU-VCLab/VOVR) one-step diffusion video restoration and super-resolution as a
VapourSynth filter. VOVR is a video model: four frames share one latent and every part of the video sees the frames
before it. NVIDIA CUDA only.

The package wraps the released model ("VOVR-Fast") of VOVR. `vsvovr/upstream` holds the model code of VOVR (commit
`cd6650b`, MIT): the DiT, the LoRA layers, the small encoder and decoder and the full VAE. One line differs from upstream:
`tae_bi/tae_bi_lr.py` imports its sibling module relatively. Parts of that code come from other projects and keep
their licences (Wan and Diffusers: Apache-2.0, TAEHV: MIT), see `vsvovr/upstream/THIRD_PARTY_NOTICES.md`. The DINOv2 model code (`facebookresearch/dinov2`, commit
`7764ea0`, Apache-2.0) is included in `vsvovr/upstream_dinov2` (layers and the vision transformer, unmodified).

## Usage

```python
import vapoursynth as vs
import vsvovr

core = vs.core
clip = core.bs.VideoSource("input.mkv")
clip = clip.resize.Bicubic(format=vs.RGBS, matrix_in_s="470bg")
clip = vsvovr.vovr(clip, scale=2)
clip = clip.resize.Bicubic(format=vs.YUV420P10, matrix_s="709")
clip.set_output()
```

- Input: progressive RGB, 8 to 16 bit integer, RGBH or RGBS. The output has the same format. Deinterlace first.
- Size: `resolution` is the short side of the output; the aspect ratio is kept and both sides are even. Without
  `resolution` the short side is `scale` times the input. `scale=1` restores without upscaling.
- `decoder="lrdec"` (default) is a small decoder that also sees the input; `decoder="fc"` is the full VAE decoder:
  more fine detail at about a third of the speed.
- `color_match="wavelet"` (default) keeps colors and brightness of the input, `"adain"` matches mean and deviation
  per channel, `"off"` keeps the colors of the model.
- `seed` selects the noise; the same seed gives the same output.

## Parameters

`vsvovr.vovr(clip, resolution=None, scale=2.0, decoder="lrdec", seed=0, color_match="wavelet", block_size=48, warmup=8,
lookahead=8, device_index=0, model_dir=None, auto_download=False, cache_blocks=2, scene_split=True, debug=False)`

| Parameter | Default | Meaning |
|---|---|---|
| `clip` | | progressive RGB clip, 8 to 16 bit integer, RGBH or RGBS; the output has the same format |
| `resolution` | `None` | short side of the output in pixels; without it `scale` times the short side of the input |
| `scale` | `2.0` | used when `resolution` is not given; 1 restores without upscaling |
| `decoder` | `"lrdec"` | `"lrdec"` (small, also sees the input, fast) or `"fc"` (full VAE decoder: more fine detail, about a third of the speed) |
| `seed` | `0` | seed of the noise; the same seed gives the same output |
| `color_match` | `"wavelet"` | `"wavelet"`, `"adain"` or `"off"` |
| `block_size` | `48` | frames restored and cached together, a multiple of 8; asking for one frame computes its whole block |
| `warmup` | `8` | source frames before a block that the stream sees first (dropped from the result), a multiple of 8 |
| `lookahead` | `8` | source frames after a block that the stream sees as well (dropped from the result) |
| `device_index` | `0` | CUDA device |
| `model_dir` | `None` | folder with the model files; default `vsvovr/models` inside the package |
| `auto_download` | `False` | download missing model files on first use |
| `cache_blocks` | `2` | finished blocks kept in system memory |
| `scene_split` | `True` | start a new stream at frames marked as scene changes (see Blocks) |
| `debug` | `False` | print timings and the upstream output to stderr |

A larger `block_size` lowers the share of the extra `warmup` and `lookahead` frames (a third at 48/8/8) at the price of a
longer wait for the first frame of a block and more system memory. Less `warmup` or `lookahead` is faster, but
neighbouring blocks agree less well where they meet.

## Blocks

The clip is cut into blocks of `block_size` frames (default 48). A block is restored as one stream that starts
`warmup` frames earlier (default 8) and ends `lookahead` frames later (default 8); those extra frames are dropped.
A block depends only on source frames, so the output is the same for linear reading and for random access. Asking for
one frame computes its whole block; `cache_blocks` finished blocks stay in system memory.

The noise of a latent depends on `seed` and on the position of its frames in the clip, so neighbouring blocks see the
same noise where their streams overlap.

With `scene_split` (default) a frame with `_SceneChangePrev` = 1, or the frame after one with `_SceneChangeNext` = 1,
starts a new stream, so no stream spans a cut. Set the properties beforehand, for example with `misc.SCDetect`;
without them nothing is split.

## How it works

The frames of a stream are resized to the output size (bilinear) and mirrored outwards to a multiple of 16. The
encoder turns them into latents, the DiT predicts the clean latents from those, Gaussian noise and DINOv2 features of
the input, and the decoder turns them back into frames. DiT and decoder run on tiles of 512 output pixels (the
training size) that overlap by 128 and are blended with cosine ramps; every tile gets DINOv2 features of its own crop.

## Models

Model files are looked up in `model_dir` (default `vsvovr/models`):

```
models/
├── dit.safetensors              (3.0 GB)
├── tae_bi.safetensors           (0.1 GB, encoder)
├── lrdec.safetensors            (0.1 GB, decoder "lrdec")
├── fcvae.safetensors            (0.5 GB, only for decoder "fc")
└── dinov2_vitb14.safetensors    (0.35 GB)
```

Nothing is downloaded unless asked for:

```
python -m vsvovr download --model-dir D:\models
python -m vsvovr download fc --model-dir D:\models
```

or `vovr(..., auto_download=True)`. The weights come from [VCLab-PolyU/VOVR](https://huggingface.co/VCLab-PolyU/VOVR)
(revision `525d811`, MIT) and DINOv2 ViT-B/14 from Meta (Apache-2.0). The download reads the upstream checkpoints
without running pickled code and stores them as safetensors. The matrices of the DiT blocks are stored as bfloat16,
the precision the model computes them in; the output is bit-identical to the float32 checkpoint at half the size.
Generated detail is not faithful to the original and must not be treated as evidence.

## Side effects in the process

- The DINOv2 code imports its layers as `dinov2.layers`: the package adds `vsvovr/upstream_dinov2` to `sys.path` when
  the models are loaded. Another top-level package named `dinov2` would collide.
- The models stay loaded for the lifetime of the process, one set per model folder, device and decoder. One stream is
  restored at a time in the process, on one worker thread.
- Without `debug`, stdout and stderr of the model code are discarded.

## Licence

MIT, see `LICENSE`. The model code of VOVR is MIT (`vsvovr/upstream/LICENSE`) with third-party parts under their own
licences (`vsvovr/upstream/THIRD_PARTY_NOTICES.md`, `vsvovr/upstream/licenses`); DINOv2 is Apache-2.0
(`vsvovr/upstream_dinov2/LICENSE`). The weights of VOVR are MIT, also as converted copies.
