"""Presenter guide PDF: every slide's title, its talking script (the speaker notes), then likely questions with answers.
Read from the built .pptx so the guide always matches the deck."""
import html
import os
import subprocess
import tempfile

from pptx import Presentation

HERE = os.path.dirname(os.path.abspath(__file__))
DECK = os.path.join(HERE, "Autonomous_GPU_Cluster_Optimization_End_Sem_CO-45.pptx")
OUT = os.path.join(HERE, "Presenter_Guide_CO-45.pdf")

QA = [
    ("What exactly is new in your work?",
     "Three things: a cluster agent that decides wait-or-act per machine on small mixed clusters, judging each machine against its own normal speed; a strict checker that catches fake kernels a standard check accepts (2.7% of our logged kernels); and teaching a small model the compiler's fusion strategy through verified examples, which took KernelBench Level 2 from 1 to 16 of 25."),
    ("Is 49% good? Bigger models do better.",
     "For a 1.7B model under the official rules it is a strong result: the model we started from scored 38%. Large models score higher, but they cannot be trained or run on a university budget. Our point is how far a small model goes with search and verification."),
    ("How do you know the kernels are not cheating?",
     "Every kernel runs in a separate process on hidden inputs at four scales and two shapes, in training and evaluation mode; we count Triton launches, flag kernels that leave the work to PyTorch, and scan for banned code. It caught all 9 cheat types we planted. We also read the fastest kernels by hand."),
    ("Did you train on the test set?",
     "No. KernelBench Levels 1, 2 and 3 are never used for training. Our training problems are generated, and any generated problem whose operation sequence matches a KernelBench Level 2 or 3 problem is removed. 80 of the 100 Level 1 problems were also never used to choose between models."),
    ("Your self-improvement result got worse officially. Does RSI not work?",
     "The loop works end to end and accepted an update that was significantly better on its own 320-kernel test (50.3% vs 45.0%, p = 0.02). Officially it scored 32% vs 42%. The lesson is that the gate's generated tasks did not represent the benchmark; the next step is a gate built from benchmark-like held-out tasks. Reporting it honestly is part of the method."),
    ("Why is the cluster agent only tested in simulation?",
     "The simulator is calibrated on real measurements, and we tested on 30 unseen scenarios per level with 3 seeds and confidence intervals. The live demo runs real training processes with real crashes on one laptop; the machine speed differences there are emulated. A real two-GPU run on Kaggle is prepared."),
    ("What does the RL agent gain over a simple rule?",
     "Under mild faults they are equal; under heavy faults the agent wins by 3.3 and 12.2 points of goodput, with 95% confidence intervals above zero. The gain comes from deciding when to wait instead of acting at once."),
    ("Why not just use torch.compile?",
     "torch.compile is our main baseline, and on many problems it is very good. Our agent beats it on 9% of Level 1 problems. The kernel agent also works where compilation is not available or a custom operation is needed, and its kernels are checked against the original code."),
    ("What is GRPO / LoRA / steering, simply?",
     "GRPO: the model writes several answers, the correct and fast ones are rewarded, and it moves towards them. LoRA: instead of changing all 1.7B weights we train small add-on matrices, which limits forgetting. Steering: adding a direction to the model's hidden state while it writes; it did not change correctness, matching published results, and its speed effect is not yet significant."),
    ("What does the live MFU demo prove?",
     "That the full loop runs on a real training job: profile, pick the slow operation, write kernels, verify them (6 of 6 passed), and swap the fastest into the running training with outputs matching PyTorch to 5e-7. A clean speed measurement of the swap is the next step; we do not claim an end-to-end speed-up yet."),
    ("How much compute did this need?",
     "About $65 of a rented H100 for all official speed numbers, plus the department's shared H100 for training and correctness."),
    ("What would you do with more time?",
     "A benchmark-like self-improvement gate; one model with both the single-operator and fusion skills (mixture of LoRA experts, queued); training on the 173 full-fusion solutions to beat torch.compile more often; and real multi-GPU runs of the cluster agent."),
]

prs = Presentation(DECK)
parts = ["<h1>Presenter guide: Autonomous GPU Cluster Optimization</h1>",
         "<p class='sub'>Group CO-45 · End-semester evaluation, 8 December 2026 · One section per slide: what the slide shows and what to say. Likely questions with answers at the end.</p>"]
for i, sl in enumerate(prs.slides, 1):
    title = ""
    for sh in sl.shapes:
        if sh.is_placeholder and sh.placeholder_format.type in (1, 3) and sh.has_text_frame:
            title = sh.text_frame.text.strip(); break
    note = sl.notes_slide.notes_text_frame.text.strip() if sl.has_notes_slide else ""
    parts.append(f"<div class='slide'><h2><span>{i}</span>{html.escape(title)}</h2><p>{html.escape(note) or '<i>(no notes)</i>'}</p></div>")
parts.append("<h1 class='qa'>Likely questions and answers</h1>")
for q, a in QA:
    parts.append(f"<div class='q'><h3>{html.escape(q)}</h3><p>{html.escape(a)}</p></div>")
css = """body{font-family:Georgia,serif;margin:0;color:#1b1b1b} @page{size:A4;margin:18mm}
h1{color:#0B6E4F;font-size:22pt;margin:0 0 4pt} h1.qa{page-break-before:always}
.sub{font-family:Arial;color:#55554f;font-size:10pt;margin-bottom:14pt}
.slide,.q{page-break-inside:avoid;margin:0 0 11pt} h2{font-size:13pt;margin:0 0 3pt;color:#0B6E4F;font-family:Arial}
h2 span{display:inline-block;width:26pt;color:#8a8a86} p{font-size:11pt;line-height:1.45;margin:0}
h3{font-family:Arial;font-size:11.5pt;margin:0 0 2pt}"""
doc = f"<!doctype html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{''.join(parts)}</body></html>"
tmp = tempfile.mkdtemp(); page = os.path.join(tmp, "g.html"); open(page, "w").write(doc)
subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu",
                f"--user-data-dir={tmp}/c", "--no-pdf-header-footer", f"--print-to-pdf={OUT}", "file://" + page],
               timeout=120, capture_output=True)
print("wrote", OUT)
