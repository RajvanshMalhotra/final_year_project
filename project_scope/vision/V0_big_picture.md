# V0 — The Big Picture

## The goal in one line
The system is called **SCOOBY** (**S**elf-**C**orrecting **O**rchestrator **O**ptimizing **B**atch **Y**ield).

Train AI models on whatever mixed computers you have, **as fast and cheap as possible**, with no human babysitting.

## Two numbers we push up
| Number | Simple meaning | Who pushes it up |
|---|---|---|
| **Goodput** | Useful training done per hour (and per rupee). Wasted or redone work doesn't count. | **RL agent**: splits the work, handles crashes and slowdowns |
| **MFU** | How much of the GPU's full power we actually use | **Kernel agent**: writes faster GPU code |

## How the pieces fit

```mermaid
graph TD
    U["You: model + data + budget"] --> P["Pick how to split training<br/>(V1 benchmarks tell us)"]
    P --> RUN["Real training run on GPUs"]
    RUN --> DET["Detector watches every GPU"]
    DET --> RL["RL agent (fast, 0.17 ms)<br/>wait / rebalance / compensate / evict / readmit"]
    RL --> RUN
    K["Kernel agent (slow, minutes)<br/>writes + checks faster GPU code"] --> SHELF["Kernel shelf<br/>(only checked kernels)"]
    SHELF --> RL
    RUN --> OUT["Trained voice model (V4)"]
```

## Who does what (28 Nov)
- W1 Evals: **Sachin + Abhishek**
- W2 Parallelism: **everyone**
- W3 rumik-oss-1 narrator: **Rajvansh**
- W4 Kernel agent + self-improvement: **Rajvansh** (help welcome)
- 🎯 First goal (simulator v3 + RL retrain): **no owner yet**
- **Claude reviews every PR** (`REVIEW_POLICY.md`)

Details: `TEAM_PLAN.md`.

## Order of work
1. **🎯 V2 first goal:** simulator v3 built from real GPU recordings, proven right, then retrain the RL agent and test it on real GPUs.
2. **V1:** benchmark the ways of splitting training (in parallel with 1; on 2 rented GPUs).
3. **V3:** kernel agent + self-improvement, after the quick test (M10).
4. **V4:** post-train rumik-oss-1 with the best setup, with the agents running.
5. **V5:** only if time allows (not decided).
6. **Throughout: benchmark everything** (`BENCHMARK_PLAN.md`). Every claim gets a strong baseline + an ablation, to find our real contributions and decide on a paper.

## The big open question
**The final deadline.** It decides how much of V3–V5 we can do.
