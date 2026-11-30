"""
"Why Your GPU Is Slower Than Its Spec" in 3Blue1Brown's manim (manimgl 1.7.2).
Script: ../narration.txt (derived from COMPUTER_ARCHITECTURE_101.md), one beat per paragraph.

    .venv/bin/manimgl beat_inside_chip.py GpuExplainer -w -l --video_dir out      # 480p draft
    .venv/bin/manimgl beat_inside_chip.py GpuExplainer -w --hd --video_dir out    # 1080p

Timing comes from ../render/timeline.json (same file as the 3D version). No LaTeX here, so
all words are Text (Pango).
Facts (NVIDIA GA102 whitepaper, Table 9 + text): 10,496 CUDA cores, 82 SMs, 128 cores/SM,
1,695 MHz boost, 35.6 peak FP32 TFLOPS, 936 GB/s, 350 W. Derived: 10,496 x 2 x 1.695 GHz
= 35.58 T; 35.6 T / 936 GB/s = 38 ops per byte; adding two 1M-element float32 lists moves
12 MB = 12.8 us of memory time vs 0.028 us of maths, so the adders idle 99.8% of the time.
"""
import json
import pathlib
import re

from manimlib import *

TIMELINE = json.loads((pathlib.Path(__file__).parent.parent / "render" / "timeline.json").read_text())
BEATS = TIMELINE["beats"]
ON, OFF, CARRY = "#FFB238", "#3A4152", "#FF5FA2"
GOOD, BAD, QUARTZ = "#5BD18B", "#FF6B5E", "#E9DDFF"
PANEL = "#1C2230"


def tokens(s):
    return re.sub(r"[^a-z0-9\- ]", " ", s.lower()).split()


def wt(beat, word, occurrence=1):
    """Estimated time of a word from its position in its beat (exact once the real voice is in)."""
    b = BEATS[beat - 1]
    words = tokens(b["text"])
    n = 0
    for i, w in enumerate(words):
        if w == word:
            n += 1
            if n == occurrence:
                return b["start"] + i / len(words) * (b["end"] - b["start"])
    raise ValueError(f"{word!r} #{occurrence} not in beat {beat}")


def start(n):
    return BEATS[n - 1]["start"]


def label(s, size=30, color=WHITE, weight=NORMAL):
    return Text(s, font_size=size, color=color, weight=weight)


def lamps(xs, y, size=0.8):
    return VGroup(*[Square(size, fill_color=OFF, fill_opacity=1, stroke_color=GREY_C).move_to(np.array([x, y, 0])) for x in xs])


class GpuExplainer(Scene):
    def at(self, t):
        if t > self.time + 1e-3:
            self.wait(t - self.time)

    def play_at(self, t, *anims, run_time=0.6):
        self.at(t)
        self.play(*anims, run_time=run_time)

    def clear_all(self, t, run_time=0.35):
        self.at(t)
        if self.mobjects:
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=run_time)

    def construct(self):
        for step in (self.b1_promise, self.b2_switches, self.b3_adder, self.b4_clock, self.b5_gpu,
                     self.b6_theory, self.b7_memory, self.b8_heat, self.b9_teamwork, self.b10_ceiling):
            step()
        self.at(TIMELINE["total"])

    # 1 ---------------------------------------------------------------- the promise
    def b1_promise(self):
        chip = RoundedRectangle(width=3.6, height=2.2, corner_radius=0.18, fill_color=PANEL, fill_opacity=1, stroke_color=GREY_B).shift(LEFT * 3.6)
        grid = VGroup(*[Square(0.14, fill_color=ON, fill_opacity=1, stroke_width=0) for _ in range(12 * 7)]).arrange_in_grid(7, 12, buff=0.1).move_to(chip)
        self.play_at(start(1), FadeIn(chip, scale=0.9), LaggedStart(*[FadeIn(d) for d in grid], lag_ratio=0.01), run_time=1.0)
        promise = label("35.6 trillion\ncalculations / second", 38, ON, BOLD).shift(RIGHT * 2.6 + UP * 1.4)
        self.play_at(wt(1, "thirty-five"), Write(promise), run_time=0.8)
        base = DOWN * 1.0 + RIGHT * 0.6
        theory = Rectangle(4.6, 0.45, fill_color=ON, fill_opacity=0.9, stroke_width=0).move_to(base + RIGHT * 2.3, aligned_edge=LEFT).shift(LEFT * 2.3 + RIGHT * 0)
        theory.move_to(base, aligned_edge=LEFT)
        real = Rectangle(1.8, 0.45, fill_color=GREY_B, fill_opacity=0.9, stroke_width=0).move_to(base + DOWN * 0.8, aligned_edge=LEFT)
        tl = label("promised", 24, GREY_A).next_to(theory, LEFT, buff=0.25)
        rl = label("real", 24, GREY_A).next_to(real, LEFT, buff=0.25)
        self.play_at(wt(1, "far"), GrowFromEdge(theory, LEFT), FadeIn(tl), run_time=0.5)
        self.play(GrowFromEdge(real, LEFT), FadeIn(rl), run_time=0.5)
        sum_ = label("5 + 3", 72, WHITE, BOLD).to_edge(DOWN, buff=0.35)
        self.play_at(wt(1, "five"), Write(sum_), run_time=0.6)

    # 2 ---------------------------------------------------------------- numbers are switches
    def b2_switches(self):
        self.clear_all(start(2))
        xs = [-1.8, -0.6, 0.6, 1.8]
        place = VGroup(*[label(s, 30, GREY_A).move_to(np.array([x, 2.3, 0])) for s, x in zip("8421", xs)])
        title = label("transistors = switches", 34, weight=BOLD).to_edge(UP, buff=0.4)
        self.play(Write(title), run_time=0.6)
        demo = Square(0.9, fill_color=OFF, fill_opacity=1, stroke_color=GREY_C).shift(UP * 0.4)
        self.play(FadeIn(demo), run_time=0.3)
        one = label("on = 1", 32, ON, BOLD).next_to(demo, RIGHT, buff=0.5)
        zero = label("off = 0", 32, GREY_A, BOLD).next_to(demo, RIGHT, buff=0.5)
        self.play_at(wt(2, "on"), demo.animate.set_fill(ON), FadeIn(one), run_time=0.3)
        self.play_at(wt(2, "off"), demo.animate.set_fill(OFF), FadeOut(one), FadeIn(zero), run_time=0.3)
        A, B = lamps(xs, 1.3), lamps(xs, 0.1)
        nA = label("5 =", 36, weight=BOLD).next_to(A, LEFT, buff=0.5)
        nB = label("3 =", 36, weight=BOLD).next_to(B, LEFT, buff=0.5)
        self.play_at(wt(2, "five"), FadeOut(demo), FadeOut(zero), FadeIn(place), FadeIn(A), FadeIn(nA), run_time=0.3)
        self.play(*[A[i].animate.set_fill(ON) for i in (1, 3)], run_time=0.4)
        self.play_at(wt(2, "three"), FadeIn(B), FadeIn(nB), run_time=0.3)
        self.play(*[B[i].animate.set_fill(ON) for i in (2, 3)], run_time=0.4)

    # 3 ---------------------------------------------------------------- the adder, like paper
    def b3_adder(self):
        self.clear_all(start(3))
        xs = [-1.2, -0.4, 0.4, 1.2]
        big = lambda s, x, y, c=WHITE: label(s, 56, c, BOLD).move_to(np.array([x, y, 0]))
        a = VGroup(*[big(d, x, 1.2) for d, x in zip("0101", xs)])
        b = VGroup(*[big(d, x, 0.2) for d, x in zip("0011", xs)])
        plus = big("+", -2.1, 0.2)
        rule = Line(np.array([-2.4, -0.35, 0]), np.array([1.6, -0.35, 0]), color=WHITE, stroke_width=3)
        self.play(FadeIn(a), FadeIn(b), FadeIn(plus), ShowCreation(rule), run_time=0.5)
        res = "1000"
        t0 = wt(3, "column")
        span = (wt(3, "each") - t0) / 4
        for k in (3, 2, 1, 0):
            box = SurroundingRectangle(VGroup(a[k], b[k]), color=CARRY, buff=0.12)
            d = big(res[k], xs[k], -0.95, ON)
            anims = [ShowCreation(box), FadeIn(d, shift=DOWN * 0.2)]
            if k > 0:
                c = label("1", 32, CARRY, BOLD).move_to(np.array([xs[k], 1.95, 0]))
                anims.append(c.animate.move_to(np.array([xs[k - 1], 1.95, 0])))
                self.add(c)
            self.play_at(t0 + (3 - k) * span, *anims, run_time=min(0.5, span * 0.8))
            self.remove(box)
        gates = VGroup(*[VGroup(RoundedRectangle(width=1.1, height=0.55, corner_radius=0.12, stroke_color=BLUE_B), label(g, 22, BLUE_B)) for g in ("XOR", "AND", "OR")])
        for g in gates:
            g[1].move_to(g[0])
        gates.arrange(DOWN, buff=0.2).shift(RIGHT * 4.4 + DOWN * 0.1)
        cap = label("one column = a few logic gates", 26, BLUE_B).next_to(gates, UP, buff=0.3)
        self.play_at(wt(3, "gates"), LaggedStart(*[FadeIn(g, shift=LEFT * 0.3) for g in gates], lag_ratio=0.2), FadeIn(cap), run_time=0.7)

    # 4 ---------------------------------------------------------------- flicker → clock → synchronization
    def b4_clock(self):
        self.clear_all(start(4))
        xs = [-1.8, -0.6, 0.6, 1.8]
        out = lamps(xs, 2.0)
        cap = label("answer wires", 26, GREY_A).next_to(out, LEFT, buff=0.4)
        self.play(FadeIn(out), FadeIn(cap), run_time=0.3)
        reading = VMobject()
        for w, bits, txt, col in [("six", "0110", "reads 6 ✗", BAD), ("four", "0100", "reads 4 ✗", BAD),
                                  ("zero", "0000", "reads 0 ✗", BAD), ("eight", "1000", "reads 8 ✓", GOOD)]:
            new = label(txt, 32, col, BOLD).next_to(out, RIGHT, buff=0.5)
            self.play_at(wt(4, w), *[out[j].animate.set_fill(ON if bits[j] == "1" else OFF) for j in range(4)],
                         FadeOut(reading), FadeIn(new), run_time=0.25)
            reading = new
        crystal = Rectangle(0.6, 1.0, fill_color=QUARTZ, fill_opacity=0.6, stroke_color=QUARTZ).move_to(LEFT * 5.4 + DOWN * 0.6)
        slow = ParametricCurve(lambda t: np.array([t, 0.35 * np.sin(2.2 * t), 0]), t_range=[0, 2.8, 0.02], color=QUARTZ, stroke_width=4).next_to(crystal, RIGHT, buff=0.3)
        mult = label("×", 40, BLUE_B, BOLD).next_to(slow, RIGHT, buff=0.3)
        pts = []
        for k in range(16):
            x0 = k * 0.22
            pts += [[x0, -0.35, 0], [x0, 0.35, 0], [x0 + 0.11, 0.35, 0], [x0 + 0.11, -0.35, 0]]
        fast = VMobject(color=BLUE, stroke_width=4).set_points_as_corners([np.array(p) for p in pts]).next_to(mult, RIGHT, buff=0.3)
        self.play_at(wt(4, "clock"), FadeIn(crystal), ShowCreation(slow), run_time=0.7)
        self.play_at(wt(4, "multiplied"), FadeIn(mult), ShowCreation(fast), run_time=0.8)
        rate = label("1.7 billion beats / second", 30, BLUE_B, BOLD).next_to(fast, DOWN, buff=0.35)
        self.play_at(wt(4, "seven"), Write(rate), run_time=0.6)
        reg = SurroundingRectangle(out, color=BLUE, buff=0.15)
        self.play_at(wt(4, "grab"), ShowCreation(reg), Flash(reg.get_corner(UR), color=BLUE_B), run_time=0.4)
        sync = label("SYNCHRONIZATION", 56, YELLOW, BOLD).to_edge(DOWN, buff=0.3)
        self.play_at(wt(4, "nobody"), FadeOut(rate), Write(sync), run_time=0.8)

    # 5 ---------------------------------------------------------------- the GPU: workshops and lanes
    def b5_gpu(self):
        self.clear_all(start(5))
        sms = VGroup(*[RoundedRectangle(width=0.5, height=0.36, corner_radius=0.05, fill_color=PANEL, fill_opacity=1, stroke_color=GREY_B, stroke_width=1) for _ in range(82)])
        sms.arrange_in_grid(6, 14, buff=0.08).shift(LEFT * 2.6 + UP * 0.6)
        self.play(LaggedStart(*[FadeIn(s) for s in sms], lag_ratio=0.01), run_time=1.0)
        n_sm = label("82 workshops (SMs)", 30, weight=BOLD).next_to(sms, UP, buff=0.35)
        self.play_at(wt(5, "eighty-two"), Write(n_sm), sms[0].animate.set_stroke(ON, 3), run_time=0.5)
        lanes = VGroup(*[Square(0.13, fill_color="#5A6378", fill_opacity=1, stroke_width=0) for _ in range(128)]).arrange_in_grid(4, 32, buff=0.04)
        lanes.shift(DOWN * 2.3 + LEFT * 0.4)
        zoom = Line(sms[0].get_bottom(), lanes.get_top() + LEFT * 2.5, color=ON, stroke_width=2)
        one_sm = label("one workshop = 128 lanes", 26, ON).next_to(lanes, RIGHT, buff=0.3).shift(UP * 0.2)
        one_sm.set_max_width(3.0)
        total = label("10,496 lanes", 34, ON, BOLD).to_edge(RIGHT, buff=0.6).shift(UP * 1.6)
        self.play_at(wt(5, "ten"), Write(total), run_time=0.6)
        self.play(ShowCreation(zoom), FadeIn(lanes), FadeIn(one_sm), run_time=0.6)
        team = lanes[:32]
        tl = label("a team of 32: same step, different numbers", 26, GREY_A).next_to(lanes, DOWN, buff=0.25)
        self.play_at(wt(5, "teams"), FadeIn(tl), run_time=0.3)
        for _ in range(3):
            self.play(team.animate.set_fill(ON), run_time=0.25)
            self.play(team.animate.set_fill("#5A6378"), run_time=0.2)

    # 6 ---------------------------------------------------------------- the theory
    def b6_theory(self):
        self.clear_all(start(6))
        parts = [("10,496 lanes", wt(6, "lanes")), ("× 2", wt(6, "two")), ("× 1.695 GHz", wt(6, "clock")), ("= 35.6 trillion / s", wt(6, "thirty-five"))]
        mobs = VGroup(*[label(p, 40, ON if i == 3 else WHITE, BOLD) for i, (p, _) in enumerate(parts)]).arrange(RIGHT, buff=0.35)
        mobs.set_max_width(13)
        fma = label("multiply + add = 2 calculations per beat", 28, GREY_A).next_to(mobs, UP, buff=0.7)
        self.play(FadeIn(fma), run_time=0.4)
        for m, (_, t) in zip(mobs, parts):
            self.play_at(t, FadeIn(m, shift=UP * 0.2), run_time=0.35)
        theory = label("the theory", 40, YELLOW, BOLD).next_to(mobs, DOWN, buff=0.8)
        self.play_at(wt(6, "that"), Write(theory), run_time=0.5)

    # 7 ---------------------------------------------------------------- reason 1: memory
    def b7_memory(self):
        self.clear_all(start(7))
        head = label("3 reasons reality is slower", 34, weight=BOLD).to_edge(UP, buff=0.35)
        one = label("1 · memory", 34, ON, BOLD).next_to(head, DOWN, buff=0.3)
        self.play(Write(head), run_time=0.5)
        self.play_at(wt(7, "memory"), FadeIn(one), run_time=0.3)
        core = RoundedRectangle(width=3.2, height=1.6, corner_radius=0.15, fill_color=PANEL, fill_opacity=1, stroke_color=ON).shift(RIGHT * 2.8 + UP * 0.2)
        cl = label("maths: 35.6 T/s", 26, ON).move_to(core)
        mem = RoundedRectangle(width=2.6, height=1.6, corner_radius=0.15, fill_color=PANEL, fill_opacity=1, stroke_color=BLUE_B).shift(LEFT * 3.4 + UP * 0.2)
        ml = label("memory: 936 GB/s", 26, BLUE_B).move_to(mem)
        pipe = Line(mem.get_right(), core.get_left(), color=BLUE_B, stroke_width=3)
        self.play(FadeIn(core), FadeIn(cl), FadeIn(mem), FadeIn(ml), ShowCreation(pipe), run_time=0.6)
        byte = Dot(radius=0.09, color=BLUE_B).move_to(pipe.get_start())
        ratio = label("≈ 38 calculations for every byte delivered", 28, YELLOW, BOLD).next_to(pipe, DOWN, buff=1.0)
        self.play_at(wt(7, "thirty-eight"), byte.animate.move_to(pipe.get_end()), Write(ratio), run_time=0.8)
        # adding two lists of a million numbers: time spent on memory vs maths
        y = -2.4
        mbar = Rectangle(8.0, 0.36, fill_color=BLUE_B, fill_opacity=0.9, stroke_width=0).move_to(np.array([-4.0, y, 0]), aligned_edge=LEFT)
        abar = Rectangle(8.0 * 0.028 / 12.8, 0.36, fill_color=ON, fill_opacity=1, stroke_width=0).move_to(np.array([-4.0, y - 0.55, 0]), aligned_edge=LEFT)
        mt = label("waiting for memory: 12.8 µs", 22, BLUE_B).next_to(mbar, RIGHT, buff=0.2)
        at_ = label("doing the maths: 0.03 µs", 22, ON).next_to(abar, RIGHT, buff=0.2)
        task = label("add two lists of 1 million numbers", 24, GREY_A).next_to(mbar, UP, buff=0.2).align_to(mbar, LEFT)
        self.play_at(wt(7, "million"), FadeOut(ratio), FadeIn(task), GrowFromEdge(mbar, LEFT), FadeIn(mt), GrowFromEdge(abar, LEFT), FadeIn(at_), run_time=0.8)
        idle = label("adders idle > 99% of the time", 30, BAD, BOLD).next_to(pipe, DOWN, buff=1.0)
        self.play_at(wt(7, "ninety-nine"), Write(idle), run_time=0.6)

    # 8 ---------------------------------------------------------------- reason 2: heat
    def b8_heat(self):
        self.clear_all(start(8))
        two = label("2 · heat", 40, ON, BOLD).to_edge(UP, buff=0.5)
        self.play(FadeIn(two), run_time=0.3)
        ticks_fast = VGroup(*[Line(UP * 0.35, DOWN * 0.35, color=BLUE, stroke_width=4).shift(RIGHT * (i * 0.42 - 5.6)) for i in range(28)]).shift(UP * 0.8)
        ticks_slow = VGroup(*[Line(UP * 0.35, DOWN * 0.35, color=BAD, stroke_width=4).shift(RIGHT * (i * 0.55 - 5.6)) for i in range(21)]).shift(DOWN * 0.6)
        lf = label("cool: full-speed beat", 24, BLUE_B).next_to(ticks_fast, UP, buff=0.2).align_to(ticks_fast, LEFT)
        ls = label("hot: the GPU slows its own beat", 24, BAD).next_to(ticks_slow, DOWN, buff=0.2).align_to(ticks_slow, LEFT)
        self.play_at(wt(8, "clock"), LaggedStart(*[ShowCreation(t) for t in ticks_fast], lag_ratio=0.03), FadeIn(lf), run_time=0.8)
        self.play_at(wt(8, "warms"), LaggedStart(*[ShowCreation(t) for t in ticks_slow], lag_ratio=0.04), FadeIn(ls), run_time=0.9)
        watts = label("power limit: 350 W", 32, BAD, BOLD).to_edge(DOWN, buff=0.5)
        self.play_at(wt(8, "watt"), Write(watts), run_time=0.6)

    # 9 ---------------------------------------------------------------- reason 3: teamwork
    def b9_teamwork(self):
        self.clear_all(start(9))
        three = label("3 · teamwork", 40, ON, BOLD).to_edge(UP, buff=0.5)
        self.play(FadeIn(three), run_time=0.3)
        xs = [-4.2, 0, 4.2]
        gpus = VGroup(*[RoundedRectangle(width=2.6, height=1.3, corner_radius=0.15, fill_color=PANEL, fill_opacity=1, stroke_color=GREY_B).move_to(np.array([x, 0.6, 0])) for x in xs])
        names = VGroup(*[label(f"GPU {i + 1}", 26).move_to(g) for i, g in enumerate(gpus)])
        links = VGroup(Line(gpus[0].get_right(), gpus[1].get_left(), color=GREY_B, stroke_width=2, ),
                       Line(gpus[1].get_right(), gpus[2].get_left(), color=GREY_B, stroke_width=2))
        self.play(FadeIn(gpus), FadeIn(names), run_time=0.5)
        lk = label("links: far slower than each GPU's own memory", 26, GREY_A).to_edge(DOWN, buff=0.7)
        self.play_at(wt(9, "links"), ShowCreation(links), FadeIn(lk), run_time=0.6)
        bars = VGroup(*[Rectangle(0.01, 0.3, fill_color=ON, fill_opacity=1, stroke_width=0).next_to(g, DOWN, buff=0.25).align_to(g, LEFT) for g in gpus])
        self.add(bars)
        targets = [2.6, 2.6, 1.1]
        self.play_at(wt(9, "every"), *[b.animate.stretch_to_fit_width(w).align_to(g, LEFT) for b, w, g in zip(bars, targets, gpus)], run_time=0.8)
        waiting = VGroup(*[label("waiting…", 22, GREY_A).next_to(bars[i], DOWN, buff=0.15) for i in (0, 1)])
        slowest = label("slowest", 24, BAD, BOLD).next_to(bars[2], DOWN, buff=0.15)
        self.play_at(wt(9, "slowest"), FadeIn(waiting), FadeIn(slowest), gpus[2].animate.set_stroke(BAD, 3), run_time=0.5)

    # 10 --------------------------------------------------------------- the ceiling
    def b10_ceiling(self):
        self.clear_all(start(10))
        ceil = DashedLine(LEFT * 5.5, RIGHT * 5.5, color=YELLOW).shift(UP * 1.6)
        cl = label("theory: 35.6 trillion / s  (every lane, every beat, never waiting)", 24, YELLOW).next_to(ceil, UP, buff=0.2)
        cl.set_max_width(11)
        self.play_at(wt(10, "ceiling"), ShowCreation(ceil), FadeIn(cl), run_time=0.6)
        bar = Rectangle(1.6, 0.01, fill_color=ON, fill_opacity=1, stroke_width=0).move_to(DOWN * 2.2, aligned_edge=DOWN)
        self.add(bar)
        self.play(bar.animate.stretch_to_fit_height(2.2).move_to(DOWN * 2.2, aligned_edge=DOWN), run_time=1.0)
        gap = Arrow(bar.get_top() + UP * 0.05, np.array([0, ceil.get_center()[1] - 0.05, 0]), buff=0).set_color(GREY_A)
        real = label("Real speed is how close you get.", 38, WHITE, BOLD).to_edge(DOWN, buff=0.25)
        self.play_at(wt(10, "real"), GrowArrow(gap), Write(real), run_time=0.8)
