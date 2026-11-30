# Project Scope — Index

**System name:** **SCOOBY** (**S**elf-**C**orrecting **O**rchestrator **O**ptimizing **B**atch **Y**ield).

**Project:** a smart helper that trains AI models on a few mixed computers, fixes problems by itself, and (later) makes the GPU code faster.

Two parts:
- **Built** = code that exists and runs today.
- **Vision** = what we are going to build next, or want to build later.

**Read first**
- [Everything to know](EVERYTHING_TO_KNOW.md): every decision, number, gap and correction
- [Team plan](TEAM_PLAN.md): who does what (W1 Evals: Sachin + Abhishek · W2 Parallelism: everyone · W3 rumik-oss-1: Rajvansh · W4 Kernel agent: Rajvansh · 🎯 First goal: no owner yet)
- [Review policy](REVIEW_POLICY.md): the team writes the code; Claude reviews every PR; reward hacking or gimmick numbers mean an automatic reject

**Plans:** [TODO](TODO.md) · [Timeline](TIMELINE.md) · [Knowledge graph](KNOWLEDGE_GRAPH.md) · [Simulator v3 plan](SIMULATOR_V3_DESIGN.md) · [Benchmark everything + paper](BENCHMARK_PLAN.md) · [GPU clocks explained](GPU_CLOCKS_EXPLAINED.md) · [Computer architecture 101](COMPUTER_ARCHITECTURE_101.md)
**Reading:** [Research summary](RESEARCH_SUMMARY.md) · [Self-improvement (RSI) reading list](RSI_READING.md) · [Cool idea](cool_idea.md) · [Chat history](history_imp.md)

## Built (what we have)

| # | Module | One line | Status |
|---|---|---|---|
| M1 | [Research](built/M1_research.md) | Read top papers, found what they miss | ✅ Done |
| M2 | [Simulator](built/M2_simulator.md) | A fake cluster where machines crash and slow down | ✅ Done |
| M3 | [Agent brain](built/M3_agent_brain.md) | Detector + planner + a model that copies the perfect player | ✅ Done |
| M4 | [RL agent](built/M4_rl_agent.md) | Agent that learned by trial and error; our best one | ✅ Done |
| M5 | [Scenarios + stress tests](built/M5_scenarios_and_stress.md) | 4 difficulty levels, bug hunting, the big benchmark | ✅ Done |
| M6 | [Calibration](built/M6_calibration.md) | Puts real Mac numbers into the simulator | ✅ Done (NVIDIA numbers missing) |
| M7 | [Test kit](built/M7_test_kit.md) | Scripts that measure real machines + DDP lesson | 🟡 Mac done, NVIDIA not run |
| M8 | [Live demo](built/M8_live_demo.md) | Real training on 3 processes, web page, agent fixes faults live | ✅ Done (on one Mac) |
| M9 | [Report + slides](built/M9_report_and_slides.md) | Midterm report, slides, video | ✅ Midterm done |
| M10 | [Kernel speed test](built/M10_kernel_test.md) | Is an LLM-written kernel faster than built-in ones? | 🟡 Written, not run |
| M11 | [GPU overload attack](built/M11_gpu_attack.md) | "Overload GPU" button: a real attack, the agent defends | ✅ Mac tested, 3090s next |

**Code size:** about 9,800 lines of Python. **Tests:** 194, all passing (28 Nov).

## Vision (what we will build)

| # | Part | One line | Status |
|---|---|---|---|
| V0 | [The big picture](vision/V0_big_picture.md) | How all the pieces fit together | 📌 Plan |
| V1 | [Distributed training benchmarks](vision/V1_distributed_benchmarks.md) | Try DDP, FSDP, HSDP, pipeline, tensor, context... and compare | ⏳ Next |
| V2 | [Retrain the agent on real hardware](vision/V2_agent_on_real_run.md) | Simulator v3 from real recordings → prove it right → retrain → test on real GPUs | 🎯 First goal |
| V3 | [Kernel agent](vision/V3_kernel_agent.md) | An LLM that writes faster GPU code (raises MFU), with self-improvement | 🧪 Testing the idea |
| V4 | [Voice model fine-tune](vision/V4_voice_finetune.md) | Post-train rumik-oss-1 to speak like a story narrator | ⏳ Later |
| V5 | [Look inside the models](vision/V5_look_inside_models.md) | See what models learn; a small 500M kernel model | 💭 Idea |
| V6 | [Parked ideas](vision/V6_parked.md) | Good ideas we are not doing now | 🅿️ Parked |
