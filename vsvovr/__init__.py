"""vsvovr: VOVR one-step diffusion video restoration and super-resolution for VapourSynth."""

from __future__ import annotations

import os

import vapoursynth as vs

__version__ = "0.1.0"

DECODERS = ("lrdec", "fc")
COLOR_MATCH = ("wavelet", "adain", "off")
BLOCK_MULTIPLE = 8


def download(decoder: str = "lrdec", model_dir: str | None = None) -> None:
    """Download the model files `decoder` needs into `model_dir` (default: `vsvovr/models`) and convert them to safetensors."""
    from . import engine

    engine.download(decoder, model_dir)


def output_size(width: int, height: int, resolution: int) -> tuple[int, int]:
    """Output (width, height) `vovr()` produces for a source of `width` x `height`."""
    from . import engine

    return engine.output_size(width, height, resolution)


def vovr(
    clip: vs.VideoNode,
    resolution: int | None = None,
    scale: float = 2.0,
    decoder: str = "lrdec",
    seed: int = 0,
    color_match: str = "wavelet",
    block_size: int = 48,
    warmup: int = 8,
    lookahead: int = 8,
    device_index: int = 0,
    model_dir: str | None = None,
    auto_download: bool = False,
    cache_blocks: int = 2,
    scene_split: bool = True,
    debug: bool = False,
) -> vs.VideoNode:
    """Restore and upscale a progressive RGB clip with VOVR.

    The aspect ratio is kept: the short side becomes `resolution`, both sides are rounded down to even numbers.

    :param clip:          progressive RGB clip, 8 to 16 bit integer, RGBH or RGBS; the output has the same format.
    :param resolution:    short side of the output in pixels; default `scale` times the short side of `clip`.
    :param scale:         used when `resolution` is not given; 1 restores without upscaling.
    :param decoder:       'lrdec' (small decoder that also sees the input, fast) or 'fc' (the full VAE decoder: more
                          fine detail, about a third of the speed).
    :param seed:          seed of the noise; the same seed gives the same output.
    :param color_match:   'wavelet' takes the low frequencies (colors, brightness) from the input, 'adain' matches
                          mean and deviation per channel, 'off' keeps the colors of the model.
    :param block_size:    frames restored and cached together, a multiple of 8. A block is the unit of random
                          access: asking for one frame computes its whole block.
    :param warmup:        source frames before a block that the stream sees first (dropped from the result), a
                          multiple of 8.
    :param lookahead:     source frames after a block that the stream sees as well (dropped from the result).
    :param device_index:  CUDA device.
    :param model_dir:     folder with the model files; default `vsvovr/models` inside the package.
    :param auto_download: download missing model files on first use.
    :param cache_blocks:  finished blocks kept in system memory.
    :param scene_split:   restore each scene on its own: frames with `_SceneChangePrev` = 1 (or after a frame with
                          `_SceneChangeNext` = 1) start a new stream. Set the properties beforehand, e.g. with
                          misc.SCDetect; without them nothing is split.
    :param debug:         print the upstream output to stderr; without it the upstream output is discarded.
    """
    import torch

    from .engine import MODEL_DIR, Engine, Params, missing_files, model_url
    from .engine import output_size as engine_output_size
    from .vsutil import frame_to_rgb, is_supported, rgb_to_frame

    name = "vovr"
    if not isinstance(clip, vs.VideoNode):
        raise vs.Error(f"{name}: clip is not a clip")
    if not is_supported(clip.format) or clip.width == 0 or clip.height == 0:
        raise vs.Error(f"{name}: only constant-format RGB clips (8 to 16 bit integer, RGBH, RGBS) are supported")
    if decoder not in DECODERS:
        raise vs.Error(f"{name}: decoder must be one of {DECODERS}")
    if color_match not in COLOR_MATCH:
        raise vs.Error(f"{name}: color_match must be one of {COLOR_MATCH}")
    if seed < 0:
        raise vs.Error(f"{name}: seed must be 0 or more")
    if block_size < BLOCK_MULTIPLE or block_size % BLOCK_MULTIPLE or warmup < 0 or warmup % BLOCK_MULTIPLE:
        raise vs.Error(f"{name}: block_size and warmup must be multiples of {BLOCK_MULTIPLE}, block_size at least {BLOCK_MULTIPLE}")
    if lookahead < 0:
        raise vs.Error(f"{name}: lookahead must be 0 or more")
    if resolution is None:
        if scale <= 0:
            raise vs.Error(f"{name}: scale must be greater than 0")
        resolution = round(min(clip.width, clip.height) * scale)
    if resolution < 64:
        raise vs.Error(f"{name}: resolution must be at least 64")
    if cache_blocks < 1:
        raise vs.Error(f"{name}: cache_blocks must be at least 1")
    if not torch.cuda.is_available():
        raise vs.Error(f"{name}: CUDA is not available")
    if not 0 <= device_index < torch.cuda.device_count():
        raise vs.Error(f"{name}: device_index {device_index} does not exist")

    model_dir = os.path.abspath(model_dir or MODEL_DIR)
    missing = missing_files(model_dir, decoder)
    if missing and auto_download:
        download(decoder, model_dir)
    elif missing:
        hints = "; ".join(f"{f} (from {model_url(f)})" for f in missing)
        raise vs.Error(f"{name}: model file not found in {model_dir!r}: {hints}. Use auto_download=True or vsvovr.download().")

    width, height = engine_output_size(clip.width, clip.height, resolution)
    params = Params(width=width, height=height, decoder=decoder, seed=seed, color_match=color_match, block_size=block_size,
                    warmup=warmup, lookahead=lookahead, device_index=device_index, model_dir=model_dir, debug=debug,
                    scene_split=scene_split)
    engine = Engine(params, clip.num_frames, cache_blocks)

    out = clip.std.BlankClip(width=width, height=height, keep=True).std.CopyFrameProps(clip)

    def inference(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        def fetch(i: int):
            frame = clip.get_frame(i)
            props = frame.props
            return frame_to_rgb(frame), props.get("_SceneChangePrev", 0) == 1, props.get("_SceneChangeNext", 0) == 1

        try:
            result = engine.frame(n, fetch)
        except RuntimeError as error:
            raise vs.Error(f"{name}: {error}") from error
        return rgb_to_frame(result, f.copy())

    return out.std.ModifyFrame(out, inference)
