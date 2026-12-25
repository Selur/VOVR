# Smoke test: vspipe -a "src=<video>" -a "models=<dir>" [-a "bs=<libbestsource>"] [-a "first=0" -a "count=48"] [-a "kw=<json>"] smoke.vpy -
import json
import os
import sys

import vapoursynth as vs

core = vs.core
here = os.path.dirname(os.path.abspath(globals().get("__file__", "smoke.vpy")))
sys.path.insert(0, os.path.dirname(here))

import vsvovr  # noqa: E402

if globals().get("bs"):
    core.std.LoadPlugin(globals()["bs"])
clip = core.bs.VideoSource(globals()["src"], cachemode=0)
first = int(globals().get("first", 0))
clip = clip[first:first + int(globals().get("count", clip.num_frames - first))]
fmt = getattr(vs, globals().get("fmt", "RGBS"))
clip = clip.resize.Bicubic(format=fmt, matrix_in_s=globals().get("matrix", "470bg"))
if globals().get("size"):  # e.g. -a "size=320x240"
    w, h = (int(v) for v in globals()["size"].split("x"))
    clip = clip.resize.Bicubic(w, h)
if globals().get("threads"):
    core.num_threads = int(globals()["threads"])
# kw: further vovr() arguments as JSON, e.g. -a "kw={\"scale\": 1}"
extra = json.loads(globals().get("kw") or "{}")
clip = vsvovr.vovr(clip, model_dir=globals()["models"], debug=bool(globals().get("debug")), **extra)
clip = clip.resize.Bicubic(format=vs.YUV444P10, matrix_s="709", range_s="full")
clip.set_output()
