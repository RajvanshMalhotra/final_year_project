# NotebookLM Video Script — "From a crystal to 5 + 3"

How to use it:
1. In NotebookLM, make a new notebook.
2. **Add a source:** copy **Part B** (everything under "SOURCE") and paste it as a new text source ("Copied text"). You can also add `COMPUTER_ARCHITECTURE_101.md` as a second source for extra detail.
3. **Make the video:** in the Studio panel, choose **Video Overview**, click the customize (pencil) option, and paste **Part A** into the instructions box.
4. Generate. NotebookLM decides the final visuals and wording itself, so the result won't match this script exactly. If something is off, regenerate with a more specific instruction (for example "spend more time on scene 6").

---

## Part A — Custom instruction (paste into the Video Overview "customize" box)

```
Make a slow, simple explainer video for a first-year engineering student with no hardware background.
Topic: how a quartz crystal's vibration becomes a computer's clock, and how the clock lets a chip add 5 + 3.
Follow the 10 scenes in the source, in order. One idea per scene. Use short sentences and everyday words.
Before each technical word (register, carry, PLL, transistor, NAND), explain it in plain words first.
Use the exact numbers and examples from the source (5 = 0101, 3 = 0011, wires reading 6 → 4 → 0 → 8, beat 1 and beat 2).
Show diagrams, not walls of text: a bending crystal with + and − signs, a slow wave above a fast on-off wave, four on/off lamps under 8-4-2-1, paper-style column addition with the carry hopping left, two timelines (normal vs too fast).
Pause on the key idea of each scene. End by saying the clock's purpose in one word: synchronization.
Length: about 5–7 minutes.
```

---

## Part B — SOURCE (paste as a text source)

### From a crystal to 5 + 3: how a computer's clock makes adding possible

**The big idea:** transistors (tiny switches) do the actual work in a chip. The **clock** decides **when** each piece of work counts. Its purpose in one word: **synchronization**.

---

#### Scene 1 — A crystal that wiggles
**Narration:** Inside every computer is a tiny slice of quartz, the same mineral sand is made of. Quartz has a special property. When you put a voltage on it, it bends. When it bends, it makes its own small voltage. This is called the piezoelectric effect. A small circuit uses this: it pushes the quartz, the quartz springs back and makes a voltage, the circuit amplifies that and pushes again. So the crystal keeps wiggling back and forth at a very steady speed, like a tuning fork.
**Example:** a quartz wristwatch's crystal wiggles exactly 32,768 times per second. That's 2 to the power 15, so the watch can halve it 15 times to get exactly one tick per second.
**Visual:** a quartz slab between two metal plates, bending left and right, with + and − signs flipping on its faces, and a smooth wave being drawn beside it.

#### Scene 2 — The wiggle becomes a beat
**Narration:** The crystal is steady but far too slow for a computer. A circuit called a PLL (phase-locked loop) makes a much faster on-off signal that stays locked to an exact multiple of the crystal. That fast on-off signal is the clock. Each moment it jumps from off to on is called one beat, or one clock cycle.
**Example:** a crystal wiggling about 27 million times a second, multiplied by about 63, gives about 1.7 billion beats a second. That's 1.7 gigahertz, typical for a GPU like the RTX 3090.
**Visual:** a slow smooth wave on top; under it a fast square on-off wave with six beats per wiggle, each beat marked with a small triangle.

#### Scene 3 — Numbers are just switches
**Narration:** Inside a chip there are no digits like 5 or 3. There are only wires that are on or off. On means 1, off means 0. With four wires, the places are worth 8, 4, 2 and 1. So 5 is off, on, off, on: 4 plus 1. Written as 0101. And 3 is off, off, on, on: 2 plus 1. Written as 0011. Each "on" is a wire with voltage on it, switched on by transistors. An RTX 3090 has about 28 billion transistors.
**Visual:** two rows of four lamps under the labels 8, 4, 2, 1. Lamps light one by one with a running total: 5 = 0101, 3 = 0011.

#### Scene 4 — Beat 1: the register grabs the numbers
**Narration:** A register is a row of tiny memory cells. It has one rule: it only copies what is on its input wires at the exact moment of a beat. Then it holds that value perfectly still until the next beat, even if the wires change. The numbers 5 and 3 are waiting on the wires. Beat 1 arrives. The registers copy 0101 and 0011 and hold them steady. That's the clock's first job: telling every part when to grab.
**Visual:** a clock line with a dot moving along it; at the beat, two empty register boxes flash and fill with 0101 and 0011.

#### Scene 5 — The adder works one column at a time
**Narration:** The adder adds exactly like you do on paper, starting from the right-hand column. Column 1: 1 plus 1 is 2, so write 0 and carry 1. Column 2: 0 plus 1 plus the carried 1 is 2, so write 0 and carry 1. Column 3: 1 plus 0 plus the carried 1 is 2, so write 0 and carry 1. Column 4: 0 plus 0 plus the carried 1 is 1, so write 1. The answer is 1000, which is 8. In the chip, each carry is a signal travelling along a wire to the next column. One column, called a full adder, is made of about five logic gates, or about 28 transistors.
**Visual:** paper-style addition 0101 + 0011; each column highlighted in turn; the carry "1" hops to the next column on the left; the answer digits appear one by one: 1000.

#### Scene 6 — While it works, the answer is wrong
**Narration:** In the chip, all four columns start at the same moment, but each column has to wait for its carry to arrive. So for a split second the output wires show wrong numbers. First they read 0110, which is 6. Then the carry reaches column two and they read 0100, which is 4. Then 0000, which is 0. Only when the carry reaches the last column do they read 1000, which is 8, the right answer. This is why nobody is allowed to read the answer until the next beat. In a real chip, all of this takes less than a billionth of a second.
**Visual:** four output lamps changing 6 → 4 → 0 → 8, marked with ✗, ✗, ✗, then ✓, while a pink carry dot travels from right to left underneath.

#### Scene 7 — Beat 2: grab the answer
**Narration:** The wires have settled on 1000. On the next beat, the output register grabs the settled wires and holds 8. So one addition takes one beat: grab the inputs, let the adder settle, grab the answer. A GPU does this on about ten thousand adders at once, about 1.7 billion times a second.
**Visual:** the clock dot reaches beat 2; the empty output register flashes and fills with 1000 = 8 ✓.

#### Scene 8 — Why not beat faster?
**Narration:** Imagine two chips doing the same addition. On the first, beat 2 comes after the answer has settled, so it grabs 8. Correct. On the second, the clock is too fast: beat 2 arrives while the carries are still travelling, and it grabs 0. Wrong. So the beat speed is limited by the slowest path in the chip. To beat faster safely, the chip needs more voltage so its switches flip faster, and more voltage means much more heat. Power grows roughly with voltage squared times clock speed. That's why a hot GPU lowers its own clock to protect itself.
**Visual:** two timelines with the same settling sequence; the "normal" beat 2 lands after the answer is 8 (green ✓); the "too fast" beat 2 lands while the wires read 0 (red ✗).

#### Scene 9 — Inside one column: switches
**Narration:** Each column of the adder is built from logic gates, and each gate is built from transistors, which are switches controlled by voltage. A NAND gate has four switches. The two at the top turn on when their input is 0 and connect the output to power, which means 1. The two at the bottom, one after the other, turn on when their input is 1; only when both are on is the output connected to ground, which means 0. So the output is 0 only when both inputs are 1. Every other gate, and so the whole adder, can be built from NAND gates. Each time a switch flips, a tiny bit of electric charge moves and turns into heat. Billions of flips per beat is where a GPU's 350 watts goes.
**Visual:** a NAND gate drawn as four switches between a power line and a ground line, going through inputs 00, 01, 10, 11; closed switches green, open ones red; output 1, 1, 1, 0.

#### Scene 10 — So what is the clock for?
**Narration:** The clock has three jobs. One: everyone moves together. Billions of parts act on the same beat, like rowers following one caller. Two: it says when an answer is finished. The wires flicker 6, 4, 0, 8, and only the value at the beat counts. Three: it holds things still. Registers grab a value on the beat and keep it steady for the next step. In one word: synchronization. The transistors do the work; the clock decides when the work counts. Clockless chips do exist, where each part sends a "done" signal to the next like passing a relay baton, but they're rare because they're much harder to design.
**Visual:** three boxes appearing one by one: "Everyone moves together", "Says when it's finished", "Holds things still", then the word SYNCHRONIZATION.

---

**Fact check notes (for us, not for the video):** the 3090 numbers (≈10,496 cores, ≈1.7 GHz boost, ≈28 billion transistors, ≈350 W) and "27 MHz × 63" are approximate, from memory; check them against NVIDIA's spec sheet before using them in a report. The watch crystal (32,768 Hz = 2¹⁵) is standard.
