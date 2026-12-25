"""The block engine and the restoration of one stream of frames.

VOVR restores a video as a stream: four frames share one latent, the DiT works through the latents in chunks of two
and every chunk sees the two latents before it through a cache; the small encoder and decoder look a few frames
ahead. A block is a run of `block_size` frames at a fixed position of the clip. It is restored as one stream that
starts `warmup` frames earlier and ends `lookahead` frames later; those extra frames are dropped from the result.
A block therefore depends only on source frames, and the output does not depend on the order in which frames are
requested. Scene changes split a block into streams, so no stream spans a cut.

One stream: the frames are resized to the output size (bilinear) and mirrored outwards to a multiple of 16, the
encoder turns them into latents, the DiT predicts the clean latents from those, Gaussian noise and DINOv2 features of
the input, and the decoder turns them back into frames. DiT and decoder run on tiles of 512 output pixels (the
training size) that overlap by 128 and are blended with cosine ramps; every tile gets DINOv2 features of its own
crop. The noise of a latent depends on `seed` and on the position of its frames in the clip, so neighbouring blocks
see the same noise where their streams overlap.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import math
import os
import sys
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock

import numpy as np
import torch
import torch.nn.functional as F

# frame number -> ((h, w, 3) float32 RGB frame in 0..1, cut before the frame, cut after the frame)
Fetch = Callable[[int], tuple[np.ndarray, bool, bool]]

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
DINOV2_DIR = os.path.join(PACKAGE_DIR, "upstream_dinov2")
MODEL_DIR = os.path.join(PACKAGE_DIR, "models")
MODEL_REPO = "VCLab-PolyU/VOVR"
MODEL_REVISION = "525d811"
DINOV2_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth"
# local file -> source: a path in the Hugging Face repository or a URL
MODEL_SOURCES = {
    "dit.safetensors": "release/dit_g02_2k_ema.pt",
    "tae_bi.safetensors": "release/tae_bi_ema.pt",
    "lrdec.safetensors": "release/lrdec_4k_ema.pt",
    "fcvae.safetensors": "release/fcvae_ema.pt",
    "dinov2_vitb14.safetensors": DINOV2_URL,
}
DECODERS = ("lrdec", "fc")
COLOR_MATCH = ("wavelet", "adain", "off")

# configs/release/dit_g02_2k.json and the arch entries of the codec checkpoints
DIT_CONFIG = dict(z_dim=16, dim=1536, ffn_dim=8960, freq_dim=256, num_heads=12, num_layers=30, chunk_attn_sizes=[2, 2, 2])
LORA_RANK = 32
TAE_ARCH = dict(enc_lookahead="stage2", dec_lookahead="stage2", super_decoder=True)
LRDEC_ARCH = dict(dec_lookahead="stage2")
FCVAE_ARCH = dict(base_dim=96, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2, temperal_downsample=[False, True, True])
LATENTS_MEAN = (1.3068, -0.0326, -0.2221, 0.1064, -0.0892, 0.02, 0.0685, -0.0698, 0.0314, -0.1548, 0.0853, -0.0282, 0.0981,
                -1.0086, -0.0086, -0.0877)
LATENTS_STD = (4.9462, 1.2425, 2.0584, 1.3359, 1.5224, 1.0824, 1.294, 1.178, 1.5164, 1.8825, 1.4508, 1.0559, 1.2388, 3.7429,
               1.2615, 3.0022)
DINOV2_LAYER = 8
DINOV2_SIZE = 448
DINOV2_GRID = 32
DINOV2_BATCH = 4
TILE = 512
TILE_OVERLAP = 128
AE_FACTOR = 8
SIZE_MULTIPLE = 16
FRAMES_PER_LATENT = 4
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ModelKey:
    """What the loaded models depend on."""
    model_dir: str
    device_index: int
    decoder: str
    debug: bool


@dataclass(frozen=True)
class Params:
    width: int
    height: int
    decoder: str
    seed: int
    color_match: str
    block_size: int
    warmup: int
    lookahead: int
    device_index: int
    model_dir: str
    debug: bool
    scene_split: bool = True


@contextlib.contextmanager
def quiet(show: bool = False):
    """Upstream code prints to stdout, which belongs to the video when vspipe writes to a pipe.

    With show the output goes to stderr; otherwise stdout and stderr are discarded: a viewer that hands its output to
    a hidden console can block on these writes from a frame thread.
    """
    if show:
        with contextlib.redirect_stdout(sys.stderr):
            yield
        return
    with open(os.devnull, "w", encoding="utf-8") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        yield


def output_size(width: int, height: int, resolution: int) -> tuple[int, int]:
    """Output (width, height): the short side becomes `resolution`, the aspect ratio is kept, both sides even."""
    factor = resolution / min(width, height)
    return max(2, int(width * factor) // 2 * 2), max(2, int(height * factor) // 2 * 2)


def model_files(decoder: str) -> list[str]:
    """Files in the model folder that `decoder` needs."""
    return ["dit.safetensors", "tae_bi.safetensors", "fcvae.safetensors" if decoder == "fc" else "lrdec.safetensors",
            "dinov2_vitb14.safetensors"]


def model_url(name: str) -> str:
    source = MODEL_SOURCES[name]
    return source if source.startswith("https://") else f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{source}"


def missing_files(model_dir: str, decoder: str) -> list[str]:
    return [name for name in model_files(decoder) if not os.path.isfile(os.path.join(model_dir, name))]


def convert(source: str, target: str, name: str) -> None:
    """Write the weights of an upstream checkpoint as safetensors; the matrices of the DiT blocks as BF16."""
    from safetensors.torch import save_file

    data = torch.load(source, map_location="cpu", weights_only=True)
    tensors = data.get("ema", data)
    if name == "dit.safetensors":
        tensors = {k: (v.to(torch.bfloat16) if _computed_in_bf16(k, v) else v) for k, v in tensors.items()}
    save_file({k: v.contiguous() for k, v in tensors.items()}, target + ".part")
    os.replace(target + ".part", target)


def download(decoder: str = "lrdec", model_dir: str | None = None) -> None:
    """Download the missing files of `decoder` into `model_dir` and convert them to safetensors."""
    from huggingface_hub import hf_hub_download

    target = model_dir or MODEL_DIR
    os.makedirs(target, exist_ok=True)
    for name in missing_files(target, decoder):
        print(f"downloading {name} ...", file=sys.stderr)
        source = MODEL_SOURCES[name]
        if source.startswith("https://"):
            cached = os.path.join(target, name + ".download")
            torch.hub.download_url_to_file(source, cached, progress=False)
            convert(cached, os.path.join(target, name), name)
            os.remove(cached)
        else:
            convert(hf_hub_download(MODEL_REPO, source, revision=MODEL_REVISION), os.path.join(target, name), name)


# ---------------------------------------------------------------- models


def _computed_in_bf16(name: str, tensor: torch.Tensor) -> bool:
    """The Linear weights of the DiT blocks only ever meet BF16 inputs, so storing them as BF16 changes no value."""
    return name.startswith("blocks.") and name.endswith(".weight") and tensor.ndim == 2


def _plain_functions(module) -> None:
    """Upstream marks a helper for `torch.compile`, which needs Triton; the plain function gives the same values."""
    for name, obj in list(vars(module).items()):
        original = getattr(obj, "_torchdynamo_orig_callable", None)
        if original is not None:
            setattr(module, name, original)


def _load_dinov2(path: str, device: torch.device, debug: bool) -> torch.nn.Module:
    """DINOv2 ViT-B/14 as the upstream hub entry builds it, weights from a local file, position grid 32 x 32."""
    from safetensors.torch import load_file
    from timm.layers.pos_embed import resample_abs_pos_embed

    if DINOV2_DIR not in sys.path:
        sys.path.insert(0, DINOV2_DIR)  # the DINOv2 code imports its layers as `dinov2.layers`
    if not debug:
        logging.getLogger("dinov2").setLevel(logging.WARNING)  # it reports its layer choice through a handler that may write to stderr
    from dinov2.models import vision_transformer as vits

    model = vits.vit_base(img_size=518, patch_size=14, init_values=1.0, ffn_layer="mlp", block_chunks=0,
                          num_register_tokens=0, interpolate_antialias=False, interpolate_offset=0.1)
    model.load_state_dict(load_file(path))
    model.pos_embed.data = resample_abs_pos_embed(model.pos_embed.data, [DINOV2_GRID, DINOV2_GRID])
    model.head = torch.nn.Identity()
    model.blocks = model.blocks[:DINOV2_LAYER + 1]  # only the features after block 8 are used
    return model.to(device).eval().requires_grad_(False)


class Models:
    """DiT, encoder, decoder and DINOv2 on one device."""

    def __init__(self, key: ModelKey):
        from safetensors.torch import load_file

        self.key = key
        self.device = torch.device("cuda", key.device_index)
        d = key.model_dir
        with quiet(key.debug), torch.cuda.device(self.device):
            from .upstream.lora_utils import inject_lora_into_wanmodel
            from .upstream.models import wan_vsr_dit
            from .upstream.tae_bi import tae_bi, tae_bi_lr

            _plain_functions(wan_vsr_dit)
            self.chunk_ranges = wan_vsr_dit.build_window_causal_chunk_ranges
            self.attention_ranges = wan_vsr_dit.chunk_attention_ranges
            self.tae_stream = tae_bi.StreamingTAEBi
            self.lrdec_stream = tae_bi_lr.StreamingLRDecoder

            dit = wan_vsr_dit.WanVSRModel(**DIT_CONFIG)
            inject_lora_into_wanmodel(dit, rank=LORA_RANK)
            dit.load_state_dict(load_file(os.path.join(d, "dit.safetensors")), strict=True)
            for name, parameter in dit.named_parameters():
                if _computed_in_bf16(name, parameter):
                    parameter.data = parameter.data.to(torch.bfloat16)  # half the video memory, same values
            self.dit = dit.to(self.device).eval().requires_grad_(False)
            tae = tae_bi.TAEBi(**TAE_ARCH)
            tae.load_state_dict(load_file(os.path.join(d, "tae_bi.safetensors")))
            self.tae = tae.to(self.device).eval().requires_grad_(False)
            self.lrdec = self.fcvae = None
            if key.decoder == "fc":
                from .upstream.vae.autoencoder_kl_wan_future_cache import AutoencoderWan

                fcvae = AutoencoderWan(**FCVAE_ARCH)
                fcvae.load_state_dict(load_file(os.path.join(d, "fcvae.safetensors")), strict=True)
                self.fcvae = fcvae.to(self.device).eval().requires_grad_(False)
            else:
                lrdec = tae_bi_lr.LRCondDecoder(**LRDEC_ARCH)
                lrdec.load_state_dict(load_file(os.path.join(d, "lrdec.safetensors")))
                self.lrdec = lrdec.to(self.device).eval().requires_grad_(False)
            self.dino = _load_dinov2(os.path.join(d, "dinov2_vitb14.safetensors"), self.device, key.debug)
        self.latents_mean = torch.tensor(LATENTS_MEAN, device=self.device).view(1, -1, 1, 1, 1)
        self.latents_std = torch.tensor(LATENTS_STD, device=self.device).view(1, -1, 1, 1, 1)
        self.image_mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.image_std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    # ---------------------------------------------------------------- one stream

    def restore(self, frames: list[np.ndarray], position: int, keep: tuple[int, int], p: Params) -> torch.Tensor:
        """Restore one stream.

        frames: (h, w, 3) float32 RGB in 0..1; position: clip frame number of frames[0]; keep: the range of `frames`
        to return. Returns [keep, height, width, 3] float16 in 0..1 on the CPU.
        """
        device = self.device
        marks = [("start", time.perf_counter())]

        def mark(label):
            torch.cuda.synchronize()
            marks.append((label, time.perf_counter()))

        height, width = p.height, p.width
        ph, pw = math.ceil(height / SIZE_MULTIPLE) * SIZE_MULTIPLE, math.ceil(width / SIZE_MULTIPLE) * SIZE_MULTIPLE
        count = len(frames)
        padded = 1 + math.ceil((count - 1) / FRAMES_PER_LATENT) * FRAMES_PER_LATENT
        latents = 1 + (padded - 1) // FRAMES_PER_LATENT
        lq = torch.from_numpy(np.stack(frames)).to(device)
        reflect = ph - height < height and pw - width < width

        def canvas(t: int) -> torch.Tensor:
            """Frame t at the padded output size (frames past the end repeat the last one): [1, 3, ph, pw] in -1..1."""
            x = lq[min(t, count - 1)].permute(2, 0, 1)[None] * 2 - 1
            if x.shape[-2:] != (height, width):
                x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)
            return F.pad(x, (0, pw - width, 0, ph - height), mode="reflect" if reflect else "replicate")

        lh, lw = ph // AE_FACTOR, pw // AE_FACTOR
        noise = torch.stack([self._noise(p.seed, position + FRAMES_PER_LATENT * k, lh, lw) for k in range(latents)], dim=1)[None].to(device)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            stream, encoded = self.tae_stream(self.tae), []
            for t in range(padded):
                encoded += stream.encode(canvas(t))
            encoded += stream.flush_encoder()
        z_lq = ((torch.stack(encoded, dim=2) - self.latents_mean) / self.latents_std).float()
        del stream, encoded
        mark("encode")
        if z_lq.shape[2:] != (latents, lh, lw):
            raise RuntimeError(f"the encoder returned {tuple(z_lq.shape[2:])} latents instead of {(latents, lh, lw)}")

        th, tw = min(TILE, ph), min(TILE, pw)
        ys, xs = _tile_starts(ph, th, TILE_OVERLAP), _tile_starts(pw, tw, TILE_OVERLAP)
        tiles = [(yi, xi, y0, x0) for yi, y0 in enumerate(ys) for xi, x0 in enumerate(xs)]
        lth, ltw = th // AE_FACTOR, tw // AE_FACTOR
        z_sum = torch.zeros_like(z_lq)
        weight_sum = torch.zeros(lh, lw, device=device)
        for batch in range(0, len(tiles), DINOV2_BATCH):
            group = tiles[batch:batch + DINOV2_BATCH]
            conditions = self._conditions(canvas, latents, [(y0, x0, th, tw) for _, _, y0, x0 in group]).cpu()
            for index, (yi, xi, y0, x0) in enumerate(group):
                ly, lx = y0 // AE_FACTOR, x0 // AE_FACTOR
                weight = (_tile_weight([v // AE_FACTOR for v in ys], yi, lth)[:, None]
                          * _tile_weight([v // AE_FACTOR for v in xs], xi, ltw)[None]).to(device)
                z_tile = self._dit_tile(z_lq[..., ly:ly + lth, lx:lx + ltw], noise[..., ly:ly + lth, lx:lx + ltw],
                                        conditions[index:index + 1].to(device))
                z_sum[..., ly:ly + lth, lx:lx + ltw] += z_tile * weight
                weight_sum[ly:ly + lth, lx:lx + ltw] += weight
            del conditions
        z = (z_sum / weight_sum) * self.latents_std + self.latents_mean
        del z_lq, noise, z_sum, weight_sum
        torch.cuda.empty_cache()
        mark("dit")

        first, last = keep
        total = torch.zeros(last - first, 3, ph, pw)
        weights = torch.zeros(ph, pw)
        for yi, xi, y0, x0 in tiles:
            ly, lx = y0 // AE_FACTOR, x0 // AE_FACTOR
            z_tile = z[:, :, :, ly:ly + lth, lx:lx + ltw].contiguous()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if self.lrdec is not None:
                    decoder = self.lrdec_stream(self.lrdec, lambda i, y0=y0, x0=x0: canvas(i)[..., y0:y0 + th, x0:x0 + tw])
                    decoded = [f for t in range(latents) for f in decoder.decode(z_tile[:, :, t])] + decoder.flush()
                    del decoder
                else:
                    decoded = [f[:, :, 0] for f in self.fcvae.decode_stream(z_tile[:, :, t:t + 1] for t in range(latents))]
            if len(decoded) != padded:
                raise RuntimeError(f"the decoder returned {len(decoded)} frames instead of {padded}")
            weight = _tile_weight(ys, yi, th)[:, None] * _tile_weight(xs, xi, tw)[None]
            total[:, :, y0:y0 + th, x0:x0 + tw] += torch.cat(decoded[first:last]).float().cpu() * weight
            weights[y0:y0 + th, x0:x0 + tw] += weight
            del decoded, z_tile
            torch.cuda.empty_cache()
        mark("decode")
        out = (total / weights)[:, :, :height, :width].mul_(0.5).add_(0.5).clamp_(0.0, 1.0).permute(0, 2, 3, 1)
        if p.color_match != "off":
            for i in range(last - first):
                reference = canvas(first + i)[:, :, :height, :width] * 0.5 + 0.5
                matched = color_match(out[i].permute(2, 0, 1)[None].to(device), reference, p.color_match)
                out[i] = matched[0].permute(1, 2, 0).cpu()
        mark("finish")
        if p.debug:
            print(f"vsvovr: {count} frames at {position}: " + " ".join(f"{b[0]} {b[1] - a[1]:.1f}s" for a, b in zip(marks, marks[1:]))
                  + f", peak video memory {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB")
        return out.to(torch.float16).contiguous()

    @staticmethod
    def _noise(seed: int, frame: int, lh: int, lw: int) -> torch.Tensor:
        """The noise of the latent whose last frame is clip frame `frame`: [16, lh, lw]."""
        generator = torch.Generator().manual_seed((seed << 32) + frame)
        return torch.randn(16, lh, lw, generator=generator)

    def _conditions(self, canvas, latents: int, tiles: list[tuple[int, int, int, int]]) -> torch.Tensor:
        """DINOv2 tokens per tile and DiT chunk: [tiles, chunks, tokens, 768]."""
        features = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(latents):
                frame = canvas(0 if k == 0 else FRAMES_PER_LATENT * k - 3)  # the first frame of the latent
                x = torch.cat([frame[..., y0:y0 + h, x0:x0 + w] for y0, x0, h, w in tiles]) * 0.5 + 0.5
                x = (x - self.image_mean) / self.image_std
                x = F.interpolate(x, DINOV2_SIZE, mode="bicubic")
                x = self.dino.prepare_tokens_with_masks(x)
                for block in self.dino.blocks:
                    x = block(x)
                features.append(x[:, 1:])
            features = torch.stack(features, dim=1)
            return torch.stack([features[:, lo:end].mean(dim=1) for _, end, lo in self.attention_ranges(latents, DIT_CONFIG["chunk_attn_sizes"])], dim=1)

    def _dit_tile(self, z_lq: torch.Tensor, noise: torch.Tensor, conditions: torch.Tensor) -> torch.Tensor:
        """One tile through the DiT, chunk by chunk with the cache of the chunks before."""
        first, chunk, _ = DIT_CONFIG["chunk_attn_sizes"]
        t = torch.ones(1, device=noise.device)
        cache = self.dit.new_kv_cache()
        outputs = []
        for k, (start, end) in enumerate(self.chunk_ranges(noise.shape[2], chunk, first)):
            x = torch.cat([z_lq[:, :, start:end], noise[:, :, start:end]], dim=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                u = self.dit(x, t, conditions[:, k:k + 1], kv_cache=cache, frame_offset=start, write_kv_cache=True)
            outputs.append(noise[:, :, start:end] - u)
        return torch.cat(outputs, dim=2)


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, tile - overlap))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _ramp(n: int, rising: bool) -> torch.Tensor:
    ramp = 0.5 - 0.5 * torch.cos(torch.linspace(0, math.pi, n + 2)[1:-1])
    return ramp if rising else ramp.flip(0)


def _tile_weight(starts: list[int], i: int, size: int) -> torch.Tensor:
    """Weights of tile i along one axis: 1 in the middle, cosine ramps over the overlaps with its neighbours."""
    w = torch.ones(size)
    if i > 0:
        n = starts[i - 1] + size - starts[i]
        w[:n] = torch.minimum(w[:n], _ramp(n, True))
    if i + 1 < len(starts):
        n = starts[i] + size - starts[i + 1]
        w[-n:] = torch.minimum(w[-n:], _ramp(n, False))
    return w


def _blur(x: torch.Tensor, sigma: float = 5.0) -> torch.Tensor:
    """Gaussian blur of [1, C, H, W], mirrored at the borders."""
    radius = min(int(4 * sigma), x.shape[-2] - 1, x.shape[-1] - 1)
    kernel = torch.exp(-torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma * sigma))
    kernel = (kernel / kernel.sum()).view(1, 1, -1)
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="reflect"), kernel[:, :, None].expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="reflect"), kernel[:, :, :, None].expand(c, 1, -1, 1), groups=c)


def color_match(sr: torch.Tensor, lq: torch.Tensor, mode: str) -> torch.Tensor:
    """[1, 3, H, W] in 0..1. 'wavelet': low frequencies (Gaussian, sigma 5) from the input; 'adain': mean and deviation per channel."""
    if mode == "wavelet":
        return (_blur(lq) + sr - _blur(sr)).clamp_(0.0, 1.0)
    if mode == "adain":
        m_t, s_t = sr.mean((2, 3), keepdim=True), sr.std((2, 3), keepdim=True) + 1e-5
        m_s, s_s = lq.mean((2, 3), keepdim=True), lq.std((2, 3), keepdim=True) + 1e-5
        return ((sr - m_t) / s_t * s_s + m_s).clamp_(0.0, 1.0)
    return sr


_models: dict[ModelKey, Models] = {}
# one stream at a time on the GPU, for all engines; also guards the model table
_gpu_lock = Lock()
# torch keeps a CPU heap per thread and never returns it: on the changing frame threads every new one adds memory
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vsvovr")


def _get_models(key: ModelKey) -> Models:
    """One set of models on the GPU per parameter set, shared by all calls in the process (worker thread only)."""
    if key not in _models:
        _models[key] = Models(key)
    return _models[key]


# ---------------------------------------------------------------- blocks


class Engine:
    def __init__(self, params: Params, num_frames: int, cache_blocks: int = 2) -> None:
        self.params = params
        self.num_frames = num_frames
        self.cache_blocks = cache_blocks
        self._lock = Lock()  # one block at a time
        self._blocks: OrderedDict[int, torch.Tensor] = OrderedDict()
        self._error: RuntimeError | None = None  # the first failure; the engine is unusable after it
        self.computed = 0  # blocks computed so far (statistics)

    def block_range(self, block: int) -> tuple[int, int]:
        first = block * self.params.block_size
        return first, min(self.num_frames, first + self.params.block_size)

    def frame(self, n: int, fetch: Fetch) -> np.ndarray:
        """Output frame `n` as a (h, w, 3) float32 RGB array in 0..1."""
        block = n // self.params.block_size
        with self._lock:
            if self._error is not None:
                raise self._error
            result = self._blocks.get(block)
            if result is None:
                try:
                    result = self._compute(block, fetch)
                except Exception as error:
                    # every frame of the block would repeat the failing run
                    self._error = RuntimeError(f"{type(error).__name__}: {error}")
                    raise self._error from error
                self._blocks[block] = result
                self.computed += 1
                while len(self._blocks) > self.cache_blocks:
                    self._blocks.popitem(last=False)
            else:
                self._blocks.move_to_end(block)
        return result[n - block * self.params.block_size].to(torch.float32).numpy()

    def _compute(self, block: int, fetch: Fetch) -> torch.Tensor:
        p = self.params
        first, end = self.block_range(block)
        start = first - min(p.warmup, first)
        stop = min(self.num_frames, end + p.lookahead)
        fetched = [fetch(i) for i in range(start, stop)]  # on the frame thread, which knows the VapourSynth environment
        return _worker.submit(self._restore, first, end, start, fetched).result()

    def _restore(self, first: int, end: int, start: int, fetched: list[tuple[np.ndarray, bool, bool]]) -> torch.Tensor:
        """Restore the frames `first` to `end` - 1 from `fetched`, the source frames from `start` on."""
        p = self.params
        cuts = self.cuts(fetched) if p.scene_split else []
        parts = []
        with _gpu_lock, quiet(p.debug), torch.cuda.device(p.device_index), torch.no_grad():
            models = _get_models(ModelKey(p.model_dir, p.device_index, p.decoder, p.debug))
            for s, e in zip([0, *cuts], [*cuts, len(fetched)]):
                if start + e <= first or start + s >= end:
                    continue  # a scene that lies in the warm-up or the look-ahead only
                keep = (max(first - start - s, 0), min(end - start, e) - s)
                parts.append(models.restore([f[0] for f in fetched[s:e]], start + s, keep, p))
                gc.collect()  # the closures of a stream hold its tensors in reference cycles
                torch.cuda.empty_cache()
        result = torch.cat(parts) if len(parts) > 1 else parts[0]
        if result.shape[0] != end - first:
            raise RuntimeError(f"VOVR returned {result.shape[0]} frames for a block of {end - first}")
        return result

    @staticmethod
    def cuts(fetched: list[tuple[np.ndarray, bool, bool]]) -> list[int]:
        """Indices i of `fetched` where a new scene starts (between i - 1 and i)."""
        return [i for i in range(1, len(fetched)) if fetched[i][1] or fetched[i - 1][2]]
