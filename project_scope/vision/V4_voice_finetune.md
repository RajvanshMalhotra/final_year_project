# V4 — Voice Model Fine-tune: The Narrator

**Status:** ⏳ Later · **problem picked: narrator** (28 Nov 2026) · **Owner: Rajvansh** · reviewer: Claude

## The cool problem
Teach the model to **speak like a story narrator**, the way audiobook narrators do:
- calm, clear **pacing**, with pauses at the right places,
- **emphasis** on the important words,
- **changing the voice for characters'** dialogue ("he whispered", "she shouted"),
- emotion that fits the scene (tense, sad, funny).

So it's not just "read the text". It's **how** to say it.

## The model
**[rumik-oss-1](https://huggingface.co/rumik-ai/rumik-oss-1)**: a 3B open text-to-speech model from Rumik AI (Bengaluru, Sep 2026). It speaks 22 Indian languages + English, handles code-switching, can be told *how* to speak with a text description, and has tags for laughs and sighs. We post-train it with **LoRA** (only small add-on weights are trained, which saves memory). (Earlier plan: Orpheus-3B.) **Check the licence on the model card first.**

## Data (audio + matching text)
| Source | Why it fits |
|---|---|
| **LibriTTS-R** | Audiobook narrators reading books, cleaned up, with text. Free. |
| **LibriVox** | Public-domain audiobooks; lots of narration with character dialogue. |
| Our own recordings | Optional: a friend narrates some story scenes |

**Rule:** don't copy a famous real narrator's voice without permission. Use public-domain narrators or our own voices.

## Steps
1. Pick 1–3 narrators from LibriTTS-R / LibriVox with lots of dialogue.
2. Cut the audio into sentences and match each to its text. Mark dialogue lines vs narration lines.
3. Post-train rumik-oss-1 with LoRA on rented GPUs, using the winning method from V1.
4. Keep the RL agent on during training, so it heals faults.
5. Check the result (below).
6. Demo: give it a short story it has never seen and let it narrate.

## How we check it
| Check | Simple meaning |
|---|---|
| Speech-to-text error rate (Whisper) | Can a transcriber understand every word? |
| Pace and pauses | Words per minute and pause length, compared with the real narrator |
| Same-voice score | Does it sound like the same narrator from start to end? |
| Listen test | Friends rate "base model vs ours": which sounds more like a narrator? |
| Dialogue test | Does the voice change for character lines? |

## Why it fits the project
- A story narration is a **long audio sequence**, so **context parallel** (V1) actually matters here.
- A long fine-tune on rented GPUs is exactly where crashes and slowdowns happen, which is the RL agent's job.
