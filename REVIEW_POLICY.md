# Review Policy — how code gets accepted

**Who reviews:** Claude acts as supervisor. The team writes the code. Claude checks every pull request (PR), runs it, and says **accept**, **fix these things**, or **reject**. Claude doesn't write feature code (decided 28 Nov 2026). It can write review comments, test ideas and plans.

**The standard:** research grade. A result is only as good as the weakest number behind it.

## Every PR must have
1. **What and why**, in plain words: what changed, and which task it finishes.
2. **Tests** for anything new. All old tests must still pass (`pytest -q` in `final_year_project/`).
3. **Proof:** if it makes numbers, the exact command to get them again, and the raw output file.
4. **A source for every new number:** measured (which file + script), published (which paper + table) or guessed (why, and how we'll test the guess).
5. **One topic only.** Small PRs are better.

## Automatic reject (no exceptions)
| ❌ Rule broken | What it looks like |
|---|---|
| **Reward hacking** | Giving the agent points for pressing buttons, or for something it can raise without real training progress; computing the score from noisy readings instead of what really happened; changing the score so a result looks better |
| **Using simulator bugs** | The agent wins by a trick that can't happen on real GPUs (like the old "stall-tick" trick) |
| **Peeking at the test** | Choosing models, settings or simulator numbers by looking at test results or held-out recordings |
| **Cherry-picking** | Showing only the best run; dropping scenarios that look bad |
| **Gimmick numbers** | Placeholder numbers shown as results (like the fixed ×1.25 "faster kernel"); guessed numbers in a main result without testing the guess |
| **Fake "real"** | Pretend or emulated behaviour described as real hardware |
| **Quietly changing a metric** | Changing how something is measured without saying so and re-running the old results |
| **Weakening tests** | Deleting, skipping or loosening tests so the PR passes |
| **Unfair comparisons** | Comparing methods with different models, data, batch sizes or precision without saying so |
| **Kernel cheating** (kernel agent) | Kernels that skip work, reuse old answers, read the correct answer, or only work on the test sizes |
| **Claims without proof** | "X% faster" with no command and no raw output |

## Will ask for fixes
- No ± ranges, or too few runs. Minimum: 5 training seeds, 30 test scenarios, 5 real runs per setup.
- Results that don't record code version, settings version, hardware and date.
- Result files edited by hand. Processing must be a script.
- Code that doesn't match the style around it, or tricky logic with no comment.

## How a PR moves
1. Make a branch named after the task, like `w2/fsdp` or `sim/noise`.
2. Open a PR on GitHub (`RajvanshMalhotra/final_year_project`) with the 5 things above.
3. Claude reads it, runs the tests, re-runs the proof command where it can, and checks the reject list.
4. Answer: **accept** / **fix these things** (with a list) / **reject** (with the rule broken).
5. Only accepted PRs get merged. Only merged code counts for results.

## Claude's old code
Code Claude wrote before 28 Nov (simulator fixes, RL agent, live demo, GPU attack) gets the same rules. Its known gimmicks are listed in `EVERYTHING_TO_KNOW.md`. They must be fixed through reviewed PRs, or the claims removed. The uncommitted GPU-attack work goes in as a PR too.
