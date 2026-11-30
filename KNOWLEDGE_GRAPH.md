# Knowledge Graph — all our work so far (28 Nov 2026)

Green = done. Yellow = half done or needs fixing. Grey = not started.

```mermaid
graph LR
    IDEA["Big idea:<br/>train on mixed GPUs,<br/>fix problems by itself"]

    IDEA --> RES["Research (22–23 Oct)<br/>gap map, prior-art check"]
    RES --> NOV["Our ideas:<br/>N1 wait or act<br/>N2 fix, don't kick out<br/>N9 kernel-writing LLM"]
    NOV --> DES["First design (23 Oct)"]

    DES --> SIM["Simulator v2<br/>fake cluster"]
    SIM --> SCN["4 levels + stress tests"]
    SIM --> AGT["Agent brain<br/>detector + MPC planner"]
    AGT --> RL["RL agent (PPO)<br/>wins on hard/chaos<br/>in the simulator"]
    MAC["Mac measurements"] --> CAL["Calibration<br/>(NVIDIA + Wi-Fi guessed)"]
    CAL --> SIM

    RL --> DEMO["Live demo<br/>(pretend faults, one Mac)"]
    DEMO --> ATK["GPU overload attack<br/>real; Mac test 78% vs 54%"]
    ATK --> GAP["Finding: real noise<br/>breaks the old agent"]
    RL --> MID["Midterm report + slides"]

    GAP --> V3["Simulator v3<br/>research grade:<br/>real recordings, proven right"]
    V3 --> RETRAIN["🎯 Retrain RL agent<br/>test on real GPUs"]

    IDEA --> TEAM["Team (28 Nov)<br/>Rajvansh, Sachin, Abhishek<br/>Claude = reviewer"]
    TEAM --> W1["W1 Evals<br/>Sachin + Abhishek"]
    TEAM --> W2["W2 Parallelism<br/>everyone<br/>DDP FSDP HSDP PP TP CP"]
    TEAM --> W3["W3 rumik-oss-1<br/>narrator voice<br/>Rajvansh"]
    TEAM --> W4["W4 Kernel agent<br/>+ self-improvement (RSI)<br/>Rajvansh"]
    W4 --> KT["Kernel speed test<br/>written, not run"]
    W4 -. "real faster kernels<br/>replace the fake ×1.25" .-> RETRAIN
    W2 --> W3
    RETRAIN -. "agent watches<br/>the voice training" .-> W3

    classDef done fill:#c8f7c5,stroke:#2e7d32,color:#000
    classDef half fill:#fff3b0,stroke:#b08800,color:#000
    classDef todo fill:#e0e0e0,stroke:#777,color:#000
    class RES,NOV,DES,SCN,AGT,MAC,DEMO,MID,TEAM done
    class SIM,RL,CAL,ATK,GAP,KT half
    class V3,RETRAIN,W1,W2,W3,W4 todo
```

## Where things live
| Thing | Place |
|---|---|
| Read first | `EVERYTHING_TO_KNOW.md`, `TEAM_PLAN.md` |
| Rules for code | `REVIEW_POLICY.md` |
| Simulator v3 plan | `docs/superpowers/specs/2026-11-28-simulator-v3-research-grade.md` |
| Research, simple version | `RESEARCH_SUMMARY.md` |
| Self-improvement reading | `RSI_READING.md` |
| Module pages | `project_scope/` |
| Code | `final_year_project/` (GitHub `final_year_project`), `spikes/` (GitHub `mlx_test`) |
| Report + slides | `report/`, `presentation/` |
