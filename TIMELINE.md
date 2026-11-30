# Timeline — our project in simple words

## 1. What we began with
- An empty folder (22 Oct 2026).
- A team of 3: Rajvansh, Abhishek and one more. The teammates left on 25 Oct; for a month it was Rajvansh + Claude.
- From 28 Nov the team is **Rajvansh, Sachin, Abhishek**, with **Claude as reviewer** (it checks code, it doesn't write it).
- Hardware: Rajvansh's Mac M2 (8 GB) and a friend's laptop (which turned out to have no NVIDIA GPU).

## 2. The original idea
Train an AI model on a few different computers at once. Computers sometimes **crash** or **get slow**, and that wastes time and money. So: a **smart agent** that notices the problem, works out what kind it is, and picks the best fix (**wait**, **give it less work**, or **kick it out**), all by itself. Goal: the most useful training per hour and per rupee.

## 3. How things went
| Date | What happened |
|---|---|
| 22 Oct | Read the top research papers and found what they miss. Picked our new ideas. |
| 23 Oct | Wrote the design. Plan: Mac + 2 NVIDIA laptops train together. Built a test kit. |
| 24 Oct | Checked the teammates' simulator and found many bugs. |
| 25 Oct | Teammates left. Claude fixed the bugs, built a harder simulator and trained the RL agent. |
| 26 Oct | Measured the Mac for real and put the numbers into the simulator. |
| 28 Oct | Built the live demo (web page, real processes, pretend faults). Midterm slides + report. |
| 1 Nov | Found the friend's laptop has **no NVIDIA GPU**. New plan: rent GPUs; try every way of splitting training. |
| 1–26 Nov | Paused. |
| 26 Nov | Made the plan files. Main parallelism focus: FSDP + HSDP. Two agents: RL (goodput) + kernel (MFU). Wrote a kernel speed test (not run yet: Colab was CPU-only). |
| 28 Nov | Voice model chosen: **rumik-oss-1**, speaking like a **narrator**. Work split into W1–W4. Built the **GPU overload attack** demo (Mac test: 78% speed kept with the agent vs 54% without). Found real noise breaks the old agent. Decided: **research-grade simulator v3**, **Claude only reviews**, and the team was assigned. |

## 4. Where we are now (28 Nov)
- The agent works in the **simulator** and in a **pretend demo** on one Mac. On real GPU noise it over-reacts.
- Nothing has run on an NVIDIA GPU yet.
- Some old results rest on **guessed numbers** (NVIDIA speed, Wi-Fi speed) and **placeholders** (the ×1.25 "faster kernel"). See `EVERYTHING_TO_KNOW.md`.
- Rajvansh is about to rent **2 GPUs**. The recording scripts needed for them **aren't written yet**.

## 5. What we are building (the full idea)
A system that trains AI models on whatever GPUs you have:
- picks the best way to split training,
- **fixes problems by itself** (RL agent),
- **writes faster GPU code** for each GPU (kernel agent, which improves itself over time),
- and as the final show, teaches **rumik-oss-1** to speak like a story narrator.

## 6. What is realistic
- ✅ A **research-grade simulator** built from real GPU recordings, and proven right on recordings it never saw.
- ✅ **Retraining the RL agent** in it, and testing it on real GPUs against simple rules.
- ✅ **Benchmarking** the main ways of splitting training on 2 rented GPUs (HSDP only as a dummy version; it needs 4).
- ✅ A **kernel agent** that writes and checks a few kernels, then a careful first step of self-improvement.
- ✅ **Post-training rumik-oss-1** as a narrator with LoRA.
- ❌ Not now (future work): Mac + NVIDIA training in the same run; a plug-and-play library for any laptop.

## 7. What we have built
Simulator (v2) · agent brain · RL agent · 4 difficulty levels + stress tests · Mac measurements + calibration · test kit for real machines · live demo with web page · GPU overload attack · kernel speed test (not run) · midterm slides and report · all the plan documents.

## 8. What's next
1. Someone takes the first goal (S1–S8). Write the recorder + setup script **before** renting.
2. Rent 2 GPUs → record → build simulator v3 → check it → retrain the agent → test on real GPUs.
3. W1 evals + shared code first, then W2 parallelism by everyone.
4. W3 narrator data + fine-tune; W4 kernel checker + agent.
5. Final report and slides.
Details: `TEAM_PLAN.md` and `TODO.md`.
