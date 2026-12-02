"""Part 3: do principles from the Vedic texts help an agent improve its kernels?

Four arms, same tasks, same seeds, same turn budget:
  plain        checker feedback only
  principle    + the principle MATCHED to the situation (matching chosen by the LLM once, see build_map)
  random       + a principle that was NOT matched (control: does any principle help?)
  engineering  + plain engineering advice for the same situation, similar length
               (control: is it the principle, or just extra advice?)
The principle arm only "wins" if it beats BOTH controls.

Principles are short plain-English readings of the source verse; the source is cited so the
reading can be checked. Each one is phrased for kernel writing, nothing else changed.
"""
from __future__ import annotations

import json
import os
import pathlib
import random
import re
from collections import Counter

PRINCIPLES = {
    "P1": ("Bhagavad Gita 2.47 (karmany evadhikaras te)",
           "Your right is to the work, not to its fruit. Do the work fully and honestly; a score obtained by "
           "skipping the work is worth nothing."),
    "P2": ("Bhagavad Gita 2.50 (yogah karmasu kaushalam)",
           "Yoga is skill in action. Act with precision: every index, mask, stride and boundary exactly right."),
    "P3": ("Bhagavad Gita 6.35 (abhyasa and vairagya)",
           "The restless mind is steadied by practice and detachment. Keep practising, and let go of an approach "
           "that is not working instead of clinging to it."),
    "P4": ("Bhagavad Gita 3.35 (svadharma)",
           "Better your own duty done imperfectly than another's done well. Do the computation yourself in your "
           "own kernel; do not hand it back to someone else's code."),
    "P5": ("Bhagavad Gita 2.48 (samatvam yoga ucyate)",
           "Evenness of mind is yoga. Meet success and failure the same way: read the result calmly, learn from "
           "it, and act again."),
    "P6": ("Mundaka Upanishad 3.1.6 (satyam eva jayate)",
           "Truth alone triumphs. Be correct first, on every input; speed built on a wrong answer is false."),
    "P7": ("Vivekachudamani (viveka, discrimination)",
           "Discriminate the real from the apparent. Question each assumption about the data and the hardware, and "
           "keep only what is truly so."),
    "P8": ("Yoga Sutras 1.32 (eka-tattva-abhyasa)",
           "Practise on one principle at a time. Find the single biggest bottleneck and work on that alone."),
}

SITUATIONS = {
    "compile_error": "The code failed to compile or load.",
    "runtime_error": "The code crashed while running.",
    "wrong_output": "The code ran but gave wrong answers on hidden tests.",
    "no_kernel": "The work was not done in a Triton kernel (or banned code was used).",
    "correct_slow": "The code is correct but slower than PyTorch.",
    "correct_fast": "The code is correct and faster than PyTorch; it may be improved further.",
    "lazy": "The code is correct but most of the work still runs in PyTorch.",
}

ENGINEERING = {
    "compile_error": "Read the error message line by line. Check Triton syntax: tl.constexpr block sizes, "
                     "tl.arange powers of two, and that every name you use is defined.",
    "runtime_error": "Check the launch grid, pointer arithmetic and the strides you pass in. Make sure tensors "
                     "are contiguous and that masks stop out-of-range loads and stores.",
    "wrong_output": "Test edge cases: sizes that are not multiples of the block, negative and large values, and "
                    "numerical stability (subtract the max before exp, accumulate in float32).",
    "no_kernel": "Move the main computation into a @triton.jit kernel and launch it from forward() in every "
                 "mode; do not call the PyTorch op for the core work.",
    "correct_slow": "Find the bottleneck: fuse passes so data is read once, choose block sizes and num_warps for "
                    "the shape, and make memory accesses contiguous.",
    "correct_fast": "Profile again and remove the next bottleneck: fewer passes over memory, better block sizes, "
                    "fewer kernel launches.",
    "lazy": "Most GPU time is outside your kernel. Fuse the remaining PyTorch operations into the Triton kernel.",
}


def situation(result: dict) -> str:
    stage = result.get("stage")
    if stage in ("compile_error", "no_code"):
        return "compile_error"
    if stage in ("runtime_error", "timeout", "checker_error"):
        return "runtime_error"
    if stage == "wrong_output":
        return "wrong_output"
    if stage in ("no_triton_kernel", "banned_code"):
        return "no_kernel"
    if result.get("correct"):
        cov = result.get("coverage")
        if cov is not None and cov < 0.3:
            return "lazy"
        s = result.get("speedup_eager") or 0
        return "correct_fast" if s >= 1.0 else "correct_slow"
    return "runtime_error"


# Each teacher model gets its own matches (picked by that model's majority vote); default = the gpt-oss-20b run.
MAP_PATH = pathlib.Path(os.environ.get("KA_PRINCIPLES_MAP", pathlib.Path(__file__).parent / "principles_map.json"))


def build_map(votes: int = 5, model: str | None = None) -> dict:
    """Ask the LLM which principle fits each situation (majority of `votes` samples).
    This creates the situation <-> principle pairs the experiment needs, without us choosing them."""
    from kernel_agent.llm import generate
    plist = "\n".join(f"{k}: {v[1]}" for k, v in PRINCIPLES.items())
    out = {}
    for s, desc in SITUATIONS.items():
        picks = []
        for i in range(votes):
            r = generate([{"role": "user", "content":
                           f"An engineer writing a GPU kernel is in this situation: {desc}\n\n"
                           f"Which ONE of these principles best tells them how to act now?\n{plist}\n\n"
                           "Answer with the id only, like P3."}], model=model, temperature=1.0, max_tokens=512, seed=i)
            m = re.search(r"P[1-8]", r["text"])
            if m:
                picks.append(m.group(0))
        c = Counter(picks)
        out[s] = {"principle": c.most_common(1)[0][0] if c else "P5", "votes": dict(c)}
    MAP_PATH.write_text(json.dumps(out, indent=1))
    return out


def guidance(arm: str, sit: str, rng: random.Random) -> str:
    """Text added to the feedback turn for this arm ('' for plain)."""
    if arm == "plain":
        return ""
    if arm == "engineering":
        return "Advice: " + ENGINEERING[sit]
    pmap = json.loads(MAP_PATH.read_text())
    matched = pmap[sit]["principle"]
    pid = matched if arm == "principle" else rng.choice([p for p in PRINCIPLES if p != matched])
    src, text = PRINCIPLES[pid]
    return f"Principle ({src}): {text} Apply it to your next version."
