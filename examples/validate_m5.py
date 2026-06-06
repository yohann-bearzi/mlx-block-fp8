#!/usr/bin/env python3
"""M5 validation — extension-backed MiMo vs ground-truth hidden states.

RUN POST-HARVEST (needs the 290 GB model loaded; won't fit alongside the
harvest's MiMo instance).

Prereqs:
  - MLX built shared (BUILD_SHARED_LIBS=ON). Extension only works vs shared MLX.
  - mlx_block_fp8 installed in the same environment.
  - Extension model file installed:
      cp mimo_v2_block_fp8_ext.py \
        $(python3 -c 'import mlx_lm,os;print(os.path.dirname(mlx_lm.__file__))')/models/mimo_v2_block_fp8.py

Gate: per-layer cos > 0.99999 vs mimo_ground_truth_m4.npz for layers
0,1,2,3,4,8,16,24,32,40 on the Einstein 29-token prefill, and top-1 = 151667.
"""
import json, os, sys
import numpy as np
import mlx.core as mx
import mlx_lm.utils as U

GT_PATH = os.path.expanduser("~/projects/mlx-block-fp8/mimo_ground_truth_m4.npz")
PROMPT_PATH = os.path.expanduser("~/projects/mlx-block-fp8/mimo_prompt.npz")
CFG_PATH = "/Volumes/TB5/llm/MiMo-V2.5-MLX/config.json"
WEIGHTS = "/Volumes/TB5/llm/MiMo-V2.5-MLX/mimo_v2.5_block_fp8.safetensors"

GT_LAYERS = [0, 1, 2, 3, 4, 8, 16, 24, 32, 40]
COS_GATE = 0.99999


def cos(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    try:
        import mlx_block_fp8
        print(f"extension: {mlx_block_fp8.__all__}")
    except ImportError:
        print("FATAL: mlx_block_fp8 not importable — extension not installed.")
        sys.exit(1)

    print("loading ground truth + prompt ...")
    gt = np.load(GT_PATH)
    ids = np.load(PROMPT_PATH)["ids"].astype(np.int32)
    print(f"  prompt: {ids.shape[0]} tokens; gt keys: {sorted(gt.files)}")

    mx.set_wired_limit(320 * 1024**3)
    cfg = json.load(open(CFG_PATH))
    cfg["model_type"] = "mimo_v2_block_fp8"
    mc, ac = U._get_classes(cfg)
    m = mc(ac.from_dict(cfg))

    print("loading weights (the 290 GB load) ...")
    w = mx.load(WEIGHTS)
    w = m.sanitize_block_fp8(w)
    m.apply_block_fp8(w)
    del w
    import gc; gc.collect()
    mx.eval(m.parameters())
    print("  model ready.")

    captured = {}
    layers = m.model.layers

    # MLX nn.Module dispatches __call__ via the CLASS, so reassigning an
    # instance __call__ doesn't intercept. Wrap each target layer in a proxy
    # object that delegates everything but taps the output.
    class _Tap:
        def __init__(self, inner, idx):
            object.__setattr__(self, "_inner", inner)
            object.__setattr__(self, "_idx", idx)
        def __call__(self, *a, **k):
            out = self._inner(*a, **k)
            h = out[0] if isinstance(out, tuple) else out
            captured[self._idx] = np.array(h.astype(mx.float32))
            return out
        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, "_inner"), name)

    for li in GT_LAYERS:
        if li >= len(layers):
            continue
        layers[li] = _Tap(layers[li], li)

    print("running prefill ...")
    c = m.make_cache()
    logits = m(mx.array(ids[None, :]), cache=c)
    mx.eval(logits)
    top1 = int(mx.argmax(logits[0, -1, :]).item())
    print(f"  top-1: {top1} (expect 151667)")

    print("\n=== per-layer cos vs ground truth ===")
    all_pass = True
    for li in GT_LAYERS:
        key = f"L{li:02d}"
        if key not in gt.files:
            print(f"  L{li:02d}: no ground truth, skip"); continue
        if li not in captured:
            print(f"  L{li:02d}: NOT CAPTURED"); all_pass = False; continue
        cval = cos(captured[li], gt[key])
        status = "PASS" if cval > COS_GATE else "FAIL"
        if cval <= COS_GATE: all_pass = False
        print(f"  L{li:02d}: cos={cval:.8f}  {status}")

    print()
    if top1 != 151667:
        print(f"TOP-1 MISMATCH: {top1} != 151667"); all_pass = False
    print("M5 RESULT:", "ALL PASS" if all_pass else "FAILURES — see above")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
