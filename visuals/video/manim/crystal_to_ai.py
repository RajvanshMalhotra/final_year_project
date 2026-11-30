"""
"From a Crystal to AI Training" in 3Blue1Brown's manim (manimgl 1.7.2), voiced by Gnani's "Shubham".
Script: ../narration_v3_spoken.txt (9 sections, one line per spoken sentence).
Timing: ../shubham/timeline_v3.json, the exact start of every spoken line, from the real audio.

    .venv/bin/manimgl crystal_to_ai.py CrystalToAI -w -l --video_dir out      # 480p draft
    .venv/bin/manimgl crystal_to_ai.py CrystalToAI -w --hd --video_dir out    # 1080p

Facts (NVIDIA GA102 whitepaper): RTX 3090 = 10,496 CUDA cores, 82 SMs, 1,695 MHz boost, 35.6 TFLOPS FP32,
24 GB GDDR6X at 936 GB/s, 28.3 billion transistors. No LaTeX: every word is Text (Pango).
"""
import json
import pathlib

from manimlib import *

TL = json.loads((pathlib.Path(__file__).parent.parent / "shubham" / "timeline_v3.json").read_text())
SEC = TL["sections"]
ON, OFF, HOT = "#FFB238", "#3A4152", "#FF6B5E"
GOOD, COOL, QUARTZ = "#5BD18B", "#58C4DD", "#E9DDFF"
PANEL = "#1C2230"


def ln(s, l=1):
    """Start time of spoken line l of section s (both 1-based)."""
    return SEC[s - 1]["lines"][l - 1]["start"]


def label(s, size=30, color=WHITE, weight=NORMAL):
    return Text(s, font_size=size, color=color, weight=weight)


def gpu_card(w=5.2, h=2.4):
    body = RoundedRectangle(width=w, height=h, corner_radius=0.2, fill_color=PANEL, fill_opacity=1, stroke_color=GREY_B)
    fans = VGroup()
    for x in (-w / 4, w / 4):
        ring = Circle(radius=h * 0.36, stroke_color=GREY_B, stroke_width=3).shift(RIGHT * x)
        blades = VGroup(*[Line(ORIGIN, UP * h * 0.32, stroke_color=GREY_A, stroke_width=5).rotate(a, about_point=ORIGIN)
                          for a in np.linspace(0, TAU, 7)[:-1]]).shift(RIGHT * x)
        fans.add(VGroup(ring, blades))
    name = label("RTX 3090", 22, GREY_A).next_to(body, DOWN, buff=0.2)
    return VGroup(body, fans, name)


def bar(width, color, h=0.42):
    return Rectangle(width=max(width, 0.01), height=h, fill_color=color, fill_opacity=0.95, stroke_width=0)


def lamps(bits, y, x0=-1.5, size=0.75, gap=1.0):
    g = VGroup()
    for i, b in enumerate(bits):
        g.add(Square(size, fill_color=ON if b == "1" else OFF, fill_opacity=1, stroke_color=GREY_C).move_to([x0 + i * gap, y, 0]))
    return g


def node_box(text, color=GREY_B, w=2.0, h=1.0, size=24):
    box = RoundedRectangle(width=w, height=h, corner_radius=0.12, fill_color=PANEL, fill_opacity=1, stroke_color=color)
    return VGroup(box, label(text, size, color).move_to(box))


class CrystalToAI(Scene):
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

    def title(self, s, color=WHITE):
        t = label(s, 30, color, BOLD).to_edge(UP, buff=0.35)
        self.play(FadeIn(t, shift=DOWN * 0.2), run_time=0.4)
        return t

    def construct(self):
        for step in (self.s1_hook, self.s2_crystal, self.s3_switches, self.s4_cpu_gpu, self.s5_neuron,
                     self.s6_memory, self.s7_clusters, self.s8_scooby, self.s9_close):
            step()
        self.at(TL["total"])

    # 1 ---------------------------------------------------------------- the performance paradox
    def s1_hook(self):
        card = gpu_card().shift(UP * 0.6)
        self.play_at(ln(1, 1), FadeIn(card, scale=0.9), run_time=0.8)
        for fan in card[1]:
            fan[1].add_updater(lambda m, dt, c=fan[0].get_center(): m.rotate(dt * 4, about_point=c))
        big = label("35,000,000,000,000", 54, ON, BOLD).next_to(card, DOWN, buff=0.6)
        unit = label("calculations every second", 26, GREY_A).next_to(big, DOWN, buff=0.15)
        self.play(Write(big), FadeIn(unit), run_time=1.2)
        self.play_at(ln(1, 2), Indicate(big, color=WHITE, scale_factor=1.06), run_time=0.8)
        self.play_at(ln(1, 4), FadeOut(big), FadeOut(unit), card.animate.scale(0.6).to_edge(UP, buff=0.4), run_time=0.6)
        base = LEFT * 3.2 + DOWN * 0.9
        theory = bar(7, ON).move_to(base, aligned_edge=LEFT)
        real = bar(2.6, GREY_B).move_to(base + DOWN * 0.9, aligned_edge=LEFT)
        tl_ = label("on paper", 24, GREY_A).next_to(theory, LEFT, buff=0.25)
        rl_ = label("real training", 24, GREY_A).next_to(real, LEFT, buff=0.25)
        self.play(GrowFromEdge(theory, LEFT), FadeIn(tl_), run_time=0.6)
        self.play(GrowFromEdge(real, LEFT), FadeIn(rl_), run_time=0.6)
        gap = label("?", 60, HOT, BOLD).next_to(real, RIGHT, buff=1.4)
        self.play(FadeIn(gap, scale=1.5), run_time=0.4)
        self.at(ln(1, 5))
        for fan in card[1]:
            fan[1].clear_updaters()
        dot = Dot(radius=0.06, color=QUARTZ).move_to(card)
        self.play(*[FadeOut(m) for m in (theory, real, tl_, rl_, gap)], card.animate.scale(4).set_opacity(0), FadeIn(dot), run_time=1.2)
        self.play(dot.animate.move_to(ORIGIN).scale(6).set_color(QUARTZ), run_time=0.8)

    # 2 ---------------------------------------------------------------- the heartbeat
    def s2_crystal(self):
        self.clear_all(ln(2, 1))
        crystal = RegularPolygon(6, fill_color=QUARTZ, fill_opacity=0.25, stroke_color=QUARTZ, stroke_width=3).scale(0.9).shift(LEFT * 4.6)
        cl = label("quartz crystal", 22, QUARTZ).next_to(crystal, DOWN, buff=0.25)
        self.play(FadeIn(crystal, scale=0.6), FadeIn(cl), run_time=0.6)
        crystal.add_updater(lambda m, dt: m.set_width(1.56 + 0.06 * np.sin(self.time * 30)))
        sine = FunctionGraph(lambda x: 0.45 * np.sin(3 * x), x_range=[-2.8, 1.2, 0.02], color=QUARTZ).shift(UP * 0.2)
        sl = label("steady vibration", 20, GREY_A).next_to(sine, DOWN, buff=0.3)
        self.play_at(ln(2, 2), ShowCreation(sine), FadeIn(sl), run_time=1.4)
        pll = node_box("phase-locked\nloop", COOL, 1.9, 1.2, 22).shift(RIGHT * 2.3 + UP * 0.2)
        a1 = Arrow(sine.get_right(), pll.get_left(), buff=0.15, stroke_color=GREY_B)
        self.play_at(ln(2, 3), FadeIn(pll), GrowArrow(a1), run_time=0.6)
        sq = VGroup()
        x, y0, y1 = 3.5, -0.25, 0.65
        for i in range(10):
            sq.add(Line([x, y0, 0], [x, y1, 0]), Line([x, y1, 0], [x + 0.14, y1, 0]), Line([x + 0.14, y1, 0], [x + 0.14, y0, 0]),
                   Line([x + 0.14, y0, 0], [x + 0.28, y0, 0]))
            x += 0.28
        sq.set_stroke(ON, 3)
        self.play(ShowCreation(sq), run_time=1.0)
        fl = label("much faster clock", 20, ON).next_to(sq, DOWN, buff=0.3)
        self.play(FadeIn(fl), run_time=0.3)
        hz = label("1,700,000,000 beats / second", 40, ON, BOLD).to_edge(DOWN, buff=0.8)
        self.play_at(ln(2, 4), Write(hz), run_time=1.0)
        self.at(ln(2, 5))
        crystal.clear_updaters()
        heart = label("the heartbeat of the chip", 28, WHITE).next_to(hz, UP, buff=0.35)
        self.play(FadeIn(heart), run_time=0.4)
        for _ in range(3):
            self.play(sq.animate.set_stroke(WHITE, 5), run_time=0.18)
            self.play(sq.animate.set_stroke(ON, 3), run_time=0.3)

    # 3 ---------------------------------------------------------------- switches to arithmetic
    def s3_switches(self):
        self.clear_all(ln(3, 1))
        t = label("28.3 billion transistors", 46, ON, BOLD)
        self.play(Write(t), run_time=0.9)
        self.play_at(ln(3, 2), t.animate.scale(0.6).to_edge(UP, buff=0.35), run_time=0.5)
        sw = VGroup(*[Square(0.6, fill_color=OFF, fill_opacity=1, stroke_color=GREY_C) for _ in range(8)]).arrange(RIGHT, buff=0.2)
        self.play(FadeIn(sw), run_time=0.4)
        on_l = label("on = 1      off = 0", 26, GREY_A).next_to(sw, DOWN, buff=0.4)
        self.play(*[s.animate.set_fill(ON) for s in sw[::2]], FadeIn(on_l), run_time=0.5)
        self.play(*[s.animate.set_fill(OFF) for s in sw[::2]], *[s.animate.set_fill(ON) for s in sw[1::2]], run_time=0.5)
        self.play_at(ln(3, 3), FadeOut(sw), FadeOut(on_l), run_time=0.3)
        g1 = node_box("AND", COOL, 1.4, 0.9).shift(LEFT * 3.4)
        g2 = node_box("XOR", COOL, 1.4, 0.9).shift(LEFT * 3.4 + DOWN * 1.3)
        add = node_box("adder", ON, 2.2, 2.0, 30).shift(RIGHT * 0.6 + DOWN * 0.65)
        arr = VGroup(Arrow(g1.get_right(), add.get_left() + UP * 0.4, buff=0.1, stroke_color=GREY_B),
                     Arrow(g2.get_right(), add.get_left() + DOWN * 0.4, buff=0.1, stroke_color=GREY_B))
        self.play(FadeIn(g1), FadeIn(g2), run_time=0.5)
        self.play(*map(GrowArrow, arr), FadeIn(add), run_time=0.7)
        self.play_at(ln(3, 4), *[FadeOut(m) for m in (g1, g2, add, arr)], run_time=0.35)
        xs0 = -1.5
        place = VGroup(*[label(s, 24, GREY_A).move_to([xs0 + i, 2.0, 0]) for i, s in enumerate("8421")])
        A, B = lamps("0101", 1.1), lamps("0011", 0.0)
        nA = label("5", 40, WHITE, BOLD).next_to(A, LEFT, buff=0.6)
        nB = label("+ 3", 40, WHITE, BOLD).next_to(B, LEFT, buff=0.6)
        line_ = Line([-2.2, -0.6, 0], [2.0, -0.6, 0], stroke_color=GREY_B)
        self.play(FadeIn(place), FadeIn(A), FadeIn(nA), run_time=0.4)
        self.play(FadeIn(B), FadeIn(nB), ShowCreation(line_), run_time=0.5)
        S = lamps("0000", -1.3)
        self.play(FadeIn(S), run_time=0.3)
        bits = [label(c, 40, ON, BOLD).move_to(S[i]) for i, c in enumerate("1000")]
        self.at(ln(3, 5))
        self.play(S[0].animate.set_fill(ON), FadeIn(bits[0]), run_time=0.3)
        for i in (1, 2, 3):
            self.play(FadeIn(bits[i]), run_time=0.25)
        eight = label("= 8", 56, GOOD, BOLD).next_to(S, RIGHT, buff=0.7)
        self.play_at(ln(3, 6), FadeIn(eight, scale=1.4), run_time=0.4)
        self.play_at(ln(3, 7), Indicate(eight, color=GOOD), run_time=0.6)

    # 4 ---------------------------------------------------------------- CPU vs GPU
    def s4_cpu_gpu(self):
        self.clear_all(ln(4, 1))
        sums = VGroup(*[label("5+3", 18, GREY_A) for _ in range(60)]).arrange_in_grid(6, 10, buff=0.25)
        self.play(LaggedStart(*[FadeIn(s) for s in sums], lag_ratio=0.02), run_time=1.0)
        self.play_at(ln(4, 2), FadeOut(sums), run_time=0.3)
        cpu_t = label("CPU", 32, COOL, BOLD).move_to(LEFT * 3.5 + UP * 2.4)
        cpu = VGroup(*[Square(1.0, fill_color=COOL, fill_opacity=0.8, stroke_width=0) for _ in range(4)]).arrange_in_grid(2, 2, buff=0.2).move_to(LEFT * 3.5 + UP * 0.3)
        cpu_s = label("a few powerful cores", 22, GREY_A).next_to(cpu, DOWN, buff=0.4)
        self.play(FadeIn(cpu_t), FadeIn(cpu), FadeIn(cpu_s), run_time=0.6)
        divider = Line(UP * 3, DOWN * 3, stroke_color=GREY_D)
        gpu_t = label("GPU", 32, ON, BOLD).move_to(RIGHT * 3.2 + UP * 2.4)
        gpu = VGroup(*[Square(0.13, fill_color=OFF, fill_opacity=1, stroke_width=0) for _ in range(24 * 14)]).arrange_in_grid(14, 24, buff=0.05).move_to(RIGHT * 3.2 + UP * 0.3)
        self.play_at(ln(4, 3), ShowCreation(divider), FadeIn(gpu_t), FadeIn(gpu), run_time=0.6)
        self.play_at(ln(4, 4), LaggedStart(*[s.animate.set_fill(ON) for s in gpu], lag_ratio=0.002), run_time=1.4)
        gpu_s = label("10,496 cores · 82 groups (SMs)", 22, ON).next_to(gpu, DOWN, buff=0.4)
        self.play_at(ln(4, 5), FadeIn(gpu_s), run_time=0.5)
        for _ in range(2):
            self.play(*[s.animate.set_fill(WHITE) for s in gpu], run_time=0.2)
            self.play(*[s.animate.set_fill(ON) for s in gpu], run_time=0.3)
        mm = label("great at matrix multiplication", 30, WHITE, BOLD).to_edge(DOWN, buff=0.45)
        self.play_at(ln(4, 6), FadeIn(mm, shift=UP * 0.2), run_time=0.5)

    # 5 ---------------------------------------------------------------- from addition to AI
    def s5_neuron(self):
        self.clear_all(ln(5, 1))
        ins = VGroup(*[Circle(radius=0.32, fill_color=PANEL, fill_opacity=1, stroke_color=COOL) for _ in range(3)]).arrange(DOWN, buff=0.6).shift(LEFT * 4)
        xl = VGroup(*[label(f"x{i+1}", 22, COOL).move_to(c) for i, c in enumerate(ins)])
        neuron = Circle(radius=0.65, fill_color=PANEL, fill_opacity=1, stroke_color=ON, stroke_width=4)
        sig = label("Σ", 40, ON, BOLD).move_to(neuron)
        edges = VGroup(*[Arrow(c.get_right(), neuron.get_left(), buff=0.1, stroke_color=GREY_B) for c in ins])
        wl = VGroup(*[label(f"× w{i+1}", 20, GREY_A).move_to(e.get_center() + UP * 0.25) for i, e in enumerate(edges)])
        self.play_at(ln(5, 2), FadeIn(ins), FadeIn(xl), run_time=0.4)
        self.play(*map(GrowArrow, edges), FadeIn(wl), FadeIn(neuron), FadeIn(sig), run_time=0.8)
        out = Arrow(neuron.get_right(), neuron.get_right() + RIGHT * 1.6, stroke_color=ON)
        self.play(GrowArrow(out), run_time=0.4)
        ma = label("x1·w1 + x2·w2 + x3·w3", 30, WHITE).to_edge(DOWN, buff=0.9)
        tag = label("multiply · add · multiply · add …", 22, ON).next_to(ma, DOWN, buff=0.2)
        self.play_at(ln(5, 3), Write(ma), FadeIn(tag), run_time=0.9)
        net = VGroup(ins, xl, neuron, sig, edges, wl, out, ma, tag)
        self.play_at(ln(5, 4), FadeOut(net), run_time=0.35)

        def grid(r, c, color, s=0.34):
            return VGroup(*[Square(s, fill_color=color, fill_opacity=0.75, stroke_color=BLACK, stroke_width=1) for _ in range(r * c)]).arrange_in_grid(r, c, buff=0)
        A, B, C = grid(5, 6, COOL), grid(6, 5, QUARTZ), grid(5, 5, ON)
        times, eq = label("×", 44), label("=", 44)
        row = VGroup(A, times, B, eq, C).arrange(RIGHT, buff=0.45)
        self.play(FadeIn(A), FadeIn(times), FadeIn(B), FadeIn(eq), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(s) for s in C], lag_ratio=0.03), run_time=1.0)
        mml = label("matrix multiplication", 28, ON, BOLD).next_to(row, UP, buff=0.5)
        self.play(FadeIn(mml), run_time=0.4)
        self.play_at(ln(5, 5), row.animate.scale(0.7).shift(UP * 0.5), mml.animate.shift(UP * 0.2), run_time=0.5)
        data = label("…and enormous amounts of data", 26, GREY_A).next_to(row, DOWN, buff=0.6)
        self.play(FadeIn(data), run_time=0.4)
        catch = label("but there's a catch", 36, HOT, BOLD).to_edge(DOWN, buff=0.5)
        self.play_at(ln(5, 6), FadeIn(catch, scale=1.2), FadeOut(data), run_time=0.4)
        wait = label("no data, no maths", 26, HOT).next_to(catch, UP, buff=0.25)
        self.play_at(ln(5, 7), FadeIn(wait), C.animate.set_fill(OFF), run_time=0.6)

    # 6 ---------------------------------------------------------------- the memory bottleneck
    def s6_memory(self):
        self.clear_all(ln(6, 1))
        mem = node_box("memory\n24 GB GDDR6X", COOL, 3.0, 2.0, 24).shift(LEFT * 4.2)
        cores = VGroup(*[Square(0.26, fill_color=OFF, fill_opacity=1, stroke_width=0) for _ in range(48)]).arrange_in_grid(6, 8, buff=0.06).shift(RIGHT * 3.6)
        cl = label("cores", 22, GREY_A).next_to(cores, DOWN, buff=0.25)
        pipe = Line(mem.get_right(), cores.get_left() + LEFT * 0.2, stroke_color=GREY_B, stroke_width=10)
        bw = label("936 GB/s", 30, COOL, BOLD).next_to(pipe, UP, buff=0.25)
        self.play(FadeIn(mem), FadeIn(cores), FadeIn(cl), ShowCreation(pipe), FadeIn(bw), run_time=0.8)
        self.play_at(ln(6, 2), Indicate(bw, color=WHITE), run_time=0.6)
        packets = VGroup(*[Square(0.16, fill_color=COOL, fill_opacity=1, stroke_width=0) for _ in range(5)])
        self.at(ln(6, 3))
        for i, p in enumerate(packets):
            p.move_to(pipe.get_start())
        waiting = label("waiting…", 24, HOT).next_to(cores, UP, buff=0.3)
        self.play(FadeIn(waiting), LaggedStart(*[p.animate.move_to(pipe.get_end()) for p in packets], lag_ratio=0.35), run_time=2.4)
        self.play(FadeOut(packets), *[c.animate.set_fill(ON) for c in cores[:6]], run_time=0.4)
        self.play_at(ln(6, 4), *[FadeOut(m) for m in (mem, cores, cl, pipe, bw, waiting)], run_time=0.35)
        lt = label("memory-bound", 32, HOT, BOLD).move_to(LEFT * 3.3 + UP * 2.2)
        rt = label("compute-bound", 32, GOOD, BOLD).move_to(RIGHT * 3.3 + UP * 2.2)
        div = Line(UP * 2.7, DOWN * 2.2, stroke_color=GREY_D)
        self.play(FadeIn(lt), FadeIn(rt), ShowCreation(div), run_time=0.5)
        vadd = label("a[i] + b[i]", 30, WHITE).move_to(LEFT * 3.3 + UP * 1.1)
        vtag = label("12 bytes moved\nfor 1 addition", 24, GREY_A).next_to(vadd, DOWN, buff=0.3)
        vbar = bar(0.25, ON).move_to(LEFT * 4.6 + DOWN * 1.3, aligned_edge=LEFT)
        vbar_l = label("cores busy", 20, GREY_A).next_to(vbar, DOWN, buff=0.15).align_to(vbar, LEFT)
        self.play_at(ln(6, 5), FadeIn(vadd), FadeIn(vtag), run_time=0.5)
        self.play(GrowFromEdge(vbar, LEFT), FadeIn(vbar_l), run_time=0.5)
        madd = label("A × B", 30, WHITE).move_to(RIGHT * 3.3 + UP * 1.1)
        mtag = label("each number reused\nagain and again", 24, GREY_A).next_to(madd, DOWN, buff=0.3)
        mbar = bar(2.6, GOOD).move_to(RIGHT * 2.0 + DOWN * 1.3, aligned_edge=LEFT)
        mbar_l = label("cores busy", 20, GREY_A).next_to(mbar, DOWN, buff=0.15).align_to(mbar, LEFT)
        self.play_at(ln(6, 6), FadeIn(madd), FadeIn(mtag), run_time=0.5)
        self.play(GrowFromEdge(mbar, LEFT), FadeIn(mbar_l), run_time=0.7)
        rule = label("move less data · reuse more of it", 32, ON, BOLD).to_edge(DOWN, buff=0.4)
        self.play_at(ln(6, 7), FadeIn(rule, shift=UP * 0.2), run_time=0.5)

    # 7 ---------------------------------------------------------------- clocks and many GPUs
    def s7_clusters(self):
        self.clear_all(ln(7, 1))
        therm = RoundedRectangle(width=0.4, height=3.0, corner_radius=0.2, stroke_color=GREY_B).shift(LEFT * 4.5 + DOWN * 0.2)
        temp = ValueTracker(0.3)
        fill = always_redraw(lambda: Rectangle(width=0.28, height=2.8 * temp.get_value(), fill_color=interpolate_color(COOL, HOT, temp.get_value()),
                                               fill_opacity=1, stroke_width=0).move_to(therm.get_bottom() + UP * (0.1 + 1.4 * temp.get_value())))
        clk = ValueTracker(1.70)
        num = always_redraw(lambda: label(f"{clk.get_value():.2f} GHz", 54, interpolate_color(ON, HOT, (1.70 - clk.get_value()) / 0.4), BOLD).move_to(RIGHT * 0.6 + UP * 0.3))
        sub = label("clock speed", 24, GREY_A).move_to(RIGHT * 0.6 + DOWN * 0.6)
        self.play_at(ln(7, 2), FadeIn(therm), FadeIn(fill), FadeIn(num), FadeIn(sub), run_time=0.5)
        self.play_at(ln(7, 3), temp.animate.set_value(0.95), clk.animate.set_value(1.35), run_time=2.6)
        self.play_at(ln(7, 4), *[FadeOut(m) for m in (therm, fill, num, sub)], run_time=0.35)
        boxes, bars, tracks = VGroup(), VGroup(), VGroup()
        for i in range(4):
            b = node_box(f"RTX 3090\n#{i+1}", GREY_B, 1.6, 1.0, 20).move_to([-4.5 + i * 3.0, 1.2, 0])
            tr = Rectangle(width=2.2, height=0.22, stroke_color=GREY_D).next_to(b, DOWN, buff=0.4)
            boxes.add(b)
            tracks.add(tr)
        links = VGroup(*[Line(boxes[i].get_right(), boxes[i + 1].get_left(), stroke_color=GREY_C) for i in range(3)])
        self.play(LaggedStart(*[FadeIn(b) for b in boxes], lag_ratio=0.2), run_time=0.8)
        self.play_at(ln(7, 5), ShowCreation(links), FadeIn(tracks), run_time=0.6)
        prog = [ValueTracker(0.0) for _ in range(4)]
        for i in range(4):
            bars.add(always_redraw(lambda i=i: Rectangle(width=max(2.2 * prog[i].get_value(), 0.01), height=0.22, fill_color=GOOD if i != 2 else HOT,
                                                         fill_opacity=1, stroke_width=0).move_to(tracks[i].get_left(), aligned_edge=LEFT)))
        self.add(bars)
        self.play(*[p.animate.set_value(0.35) for p in prog], run_time=1.0)
        self.play_at(ln(7, 6), boxes[2][0].animate.set_stroke(HOT, 4), boxes[2][1].animate.set_color(HOT), run_time=0.3)
        self.play(*[prog[i].animate.set_value(1.0) for i in (0, 1, 3)], prog[2].animate.set_value(0.5), run_time=1.6)
        waits = VGroup(*[label("waiting", 18, HOT).next_to(tracks[i], DOWN, buff=0.15) for i in (0, 1, 3)])
        self.play(FadeIn(waits), run_time=0.4)
        mis = label("same GPU, same spec sheet, different behaviour", 26, WHITE).to_edge(DOWN, buff=0.6)
        self.play_at(ln(7, 7), FadeIn(mis), run_time=0.5)

    # 8 ---------------------------------------------------------------- SCOOBY (built vs next, as it really stands)
    def s8_scooby(self):
        self.clear_all(ln(8, 1))
        letters = VGroup(*[label(c, 96, ON, BOLD) for c in "SCOOBY"]).arrange(RIGHT, buff=0.12).shift(UP * 1.0)
        self.play(LaggedStart(*[FadeIn(l, shift=DOWN * 0.4) for l in letters], lag_ratio=0.12), run_time=1.0)
        acr = label("Self-Correcting Orchestrator Optimizing Batch Yield", 30, WHITE).next_to(letters, DOWN, buff=0.5)
        self.play(Write(acr), run_time=1.4)
        self.play_at(ln(8, 2), VGroup(letters, acr).animate.scale(0.45).to_edge(UP, buff=0.3), run_time=0.6)
        rec = node_box("recovery agent", GOOD, 4.8, 0.8, 28).move_to(LEFT * 3.4 + UP * 1.6)
        ker = node_box("kernel agent", COOL, 4.8, 0.8, 28).move_to(RIGHT * 3.4 + UP * 1.6)
        built = label("built", 22, GOOD, BOLD).next_to(rec, DOWN, buff=0.15)
        nxt = label("next", 22, COOL, BOLD).next_to(ker, DOWN, buff=0.15)
        self.play(FadeIn(rec), FadeIn(ker), run_time=0.5)
        self.play(FadeIn(built), FadeIn(nxt), run_time=0.4)
        self.play_at(ln(8, 3), ker.animate.set_opacity(0.25), nxt.animate.set_opacity(0.25), Indicate(rec, color=GOOD), run_time=0.6)
        gpus = VGroup(*[node_box(f"GPU {i+1}", GREY_B, 1.25, 0.7, 20) for i in range(4)]).arrange(RIGHT, buff=0.25).move_to(LEFT * 3.4 + DOWN * 0.1)
        self.play_at(ln(8, 4), FadeIn(gpus), run_time=0.4)
        self.play(gpus[2][0].animate.set_stroke(HOT, 4), gpus[2][1].animate.set_color(HOT), run_time=0.4)
        opts = VGroup(label("wait", 24, GREY_A), label("move work away", 24, GREY_A), label("remove · bring back later", 24, GREY_A)).arrange(DOWN, buff=0.22, aligned_edge=LEFT).next_to(gpus, DOWN, buff=0.45)
        self.play(LaggedStart(*[FadeIn(o, shift=RIGHT * 0.2) for o in opts], lag_ratio=0.4), run_time=1.2)
        self.play(opts[1].animate.set_color(GOOD), run_time=0.3)
        self.play(gpus[2].animate.set_opacity(0.3), run_time=0.4)

        # right half: the evidence, one panel at a time
        def panel(title, rows, note):
            ttl = label(title, 24, WHITE, BOLD)
            g = VGroup(ttl)
            for name, val, width, col in rows:
                b = bar(width, col, 0.36)
                g.add(VGroup(label(name, 20, GREY_A), b, label(val, 20, col, BOLD)).arrange(RIGHT, buff=0.2))
            g.add(label(note, 18, GREY_B))
            g.arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to(RIGHT * 3.4 + DOWN * 0.6)
            return g
        sim = panel("simulation: RL vs best simple rule",
                    [("frequent faults", "+12.2 pts", 2.6, GOOD), ("calm", "≈ tie", 0.15, GREY_B)],
                    "first simulator, 100 test runs")
        self.play_at(ln(8, 5), FadeIn(sim), run_time=0.6)
        live = panel("live test on a Mac: one GPU overloaded",
                     [("with agent   ", "78% speed kept", 2.6 * 0.78, GOOD), ("without agent", "54%", 2.6 * 0.54, HOT)],
                     "real training processes, one run")
        self.play_at(ln(8, 6), FadeOut(sim), run_time=0.3)
        self.play(FadeIn(live[0]), run_time=0.3)
        for row in live[1:3]:
            self.play(FadeIn(row[0]), GrowFromEdge(row[1], LEFT), FadeIn(row[2]), run_time=0.6)
        self.play(FadeIn(live[3]), run_time=0.3)
        caveat = label("not perfect yet: a planner that sees the future\nstill beats it in the heaviest chaos", 22, HOT).move_to(RIGHT * 3.4 + DOWN * 0.6)
        self.play_at(ln(8, 7), FadeOut(live), run_time=0.3)
        self.play(FadeIn(caveat), run_time=0.5)

        left = VGroup(gpus, opts)
        self.play_at(ln(8, 8), FadeOut(caveat), rec.animate.set_opacity(0.25), built.animate.set_opacity(0.25), left.animate.set_opacity(0.25),
                     ker.animate.set_opacity(1), nxt.animate.set_opacity(1), run_time=0.5)
        self.play(Indicate(nxt, color=COOL), run_time=0.5)
        slow = node_box("memory-bound\nkernel", HOT, 2.2, 1.1, 20).move_to(RIGHT * 1.9 + DOWN * 0.3)
        fast = node_box("faster\nkernel", GOOD, 2.2, 1.1, 20).move_to(RIGHT * 5.0 + DOWN * 0.3)
        fast[0].set_stroke(GOOD, 2).set_style(stroke_opacity=1)
        k_arr = Arrow(slow.get_right(), fast.get_left(), buff=0.12, stroke_color=COOL)
        self.play_at(ln(8, 9), FadeIn(slow), run_time=0.4)
        self.play(ShowCreation(k_arr), FadeIn(fast), run_time=0.7)
        check = label("planned: every change checked against the original", 22, GOOD).next_to(VGroup(slow, fast), DOWN, buff=0.45)
        self.play_at(ln(8, 10), FadeIn(check), run_time=0.5)
        self.play_at(ln(8, 11), *[FadeOut(m) for m in (slow, fast, k_arr, check)], rec.animate.set_opacity(1), built.animate.set_opacity(1),
                     left.animate.set_opacity(1), run_time=0.5)
        now = node_box("today: some numbers guessed", HOT, 4.2, 0.8, 22).move_to(RIGHT * 3.4 + DOWN * 0.2)
        then = node_box("next: real GPU measurements\nclocks · temperatures · speed", GOOD, 4.2, 1.1, 22).move_to(RIGHT * 3.4 + DOWN * 1.9)
        arr2 = Arrow(now.get_bottom(), then.get_top(), buff=0.1, stroke_color=GREY_B)
        self.play(FadeIn(now), run_time=0.4)
        self.play(GrowArrow(arr2), FadeIn(then), run_time=0.7)

    # 9 ---------------------------------------------------------------- the bigger picture
    def s9_close(self):
        self.clear_all(ln(9, 1))
        base = LEFT * 3.0
        theory = bar(7, ON).move_to(base + UP * 0.6, aligned_edge=LEFT)
        real = bar(2.6, GREY_B).move_to(base + DOWN * 0.3, aligned_edge=LEFT)
        tl_ = label("how fast it can calculate", 22, GREY_A).next_to(theory, UP, buff=0.15).align_to(theory, LEFT)
        rl_ = label("how fast it really trains", 22, GREY_A).next_to(real, DOWN, buff=0.15).align_to(real, LEFT)
        self.play(GrowFromEdge(theory, LEFT), FadeIn(tl_), GrowFromEdge(real, LEFT), FadeIn(rl_), run_time=0.8)
        target = bar(6.0, GOOD).move_to(real, aligned_edge=LEFT)
        self.play_at(ln(9, 2), Transform(real, target), run_time=1.6)
        self.play_at(ln(9, 3), *[FadeOut(m) for m in (theory, real, tl_, rl_)], run_time=0.4)
        name = label("SCOOBY", 110, ON, BOLD).shift(UP * 0.4)
        line2 = label("making every GPU count", 36, WHITE).next_to(name, DOWN, buff=0.4)
        self.play(FadeIn(name, scale=0.8), run_time=0.7)
        self.play(FadeIn(line2, shift=UP * 0.2), run_time=0.6)
