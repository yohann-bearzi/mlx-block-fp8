#!/usr/bin/env python3
"""Live HumanEval/0 generation through the EXTENSION-backed MiMo.

Streams tokens as they decode. Greedy by default; --sample for the harvest's
temp=1.0/top_p=0.95/seed=0 config.
"""
import sys, json, time
import mlx.core as mx
import mlx_lm.utils as U
from transformers import AutoTokenizer

CFG = "/Volumes/TB5/llm/MiMo-V2.5-MLX/config.json"
WTS = "/Volumes/TB5/llm/MiMo-V2.5-MLX/mimo_v2.5_block_fp8.safetensors"
TOK_DIR = "/Volumes/TB5/llm/MiMo-V2.5-MLX"   # tokenizer files are in the HF repo
STOP = {151645, 151643}
MAX_NEW = 512

HUMANEVAL_0 = '''from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each other than
    given threshold.
    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)
    False
    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)
    True
    """
'''

def main():
    sample = "--sample" in sys.argv
    print("loading tokenizer ...")
    tok = AutoTokenizer.from_pretrained(TOK_DIR, trust_remote_code=True)

    # Build the chat-templated prompt (MiMo is a chat/reasoning model)
    msgs = [{"role": "user", "content":
             "Complete the following Python function:\n\n" + HUMANEVAL_0}]
    prompt_ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    # normalize to a plain python list of ints
    if hasattr(prompt_ids, 'input_ids'):
        prompt_ids = prompt_ids['input_ids']
    if hasattr(prompt_ids, 'tolist'):
        prompt_ids = prompt_ids.tolist()
    prompt_ids = [int(t) for t in prompt_ids]
    print(f"prompt: {len(prompt_ids)} tokens")

    print("loading MiMo via extension model file (290 GB) ...")
    mx.set_wired_limit(320 * 1024**3)
    cfg = json.load(open(CFG)); cfg["model_type"] = "mimo_v2_block_fp8"
    mc, ac = U._get_classes(cfg)
    m = mc(ac.from_dict(cfg))
    w = mx.load(WTS); w = m.sanitize_block_fp8(w); m.apply_block_fp8(w); del w
    import gc; gc.collect(); mx.eval(m.parameters())

    # confirm extension is live
    import mlx_lm.models.mimo_v2_block_fp8 as MOD
    print("extension active:", MOD._bfp8 is not None)

    cache = m.make_cache()
    cur = mx.array([prompt_ids])

    print("\n" + "="*60)
    print("GENERATING (extension-backed MiMo) — live:")
    print("="*60)

    def sample_tok(logits):
        if not sample:
            return int(mx.argmax(logits).item())
        logits = logits / 1.0  # temp=1.0
        probs = mx.softmax(logits, axis=-1)
        sp = mx.sort(probs)[::-1]; si = mx.argsort(probs)[::-1]
        cum = mx.cumsum(sp)
        mask = cum <= 0.95
        mask[0] = True  # keep at least top-1
        sp = sp * mask; sp = sp / sp.sum()
        choice = int(mx.random.categorical(mx.log(sp[None]+1e-12)).item())
        return int(si[choice].item())

    if sample:
        mx.random.seed(0)

    t0 = time.time(); n = 0; piece = ""
    for _ in range(MAX_NEW):
        lg = m(cur, cache=cache)
        t = sample_tok(lg[0, -1, :])
        n += 1
        if t in STOP:
            break
        piece = tok.decode([t])
        sys.stdout.write(piece); sys.stdout.flush()
        cur = mx.array([[t]])
    dt = time.time() - t0
    print("\n" + "="*60)
    print(f"{n} tokens in {dt:.1f}s = {n/dt:.1f} tok/s  (mode: {'sampled' if sample else 'greedy'})")

if __name__ == "__main__":
    main()
