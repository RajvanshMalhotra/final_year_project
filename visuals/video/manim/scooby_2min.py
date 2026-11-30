"""
SCOOBY in under 2 minutes, in 3Blue1Brown's manim (manimgl 1.7.2), voiced by Gnani's "Shubham" at 1.2x.
Script: ../narration_2min.txt (8 sections, one line per spoken sentence). Captions use the narration's own words.
Timing: ../shubham/timeline_v3.json (built by `SCRIPT=narration_2min.txt make_timeline.py lines_2min`).

    .venv/bin/manimgl scooby_2min.py Scooby2Min -w -l -c "#000000" --video_dir out      # 480p draft
    .venv/bin/manimgl scooby_2min.py Scooby2Min -w --hd -c "#000000" --video_dir out_hd # 1080p

Most motion is updaters (flowing pulses, waves, twinkle), which cost no timeline time; one-shot animations are
budgeted inside each spoken line. construct() prints DRIFT if a section runs past the next section's start.

Facts (NVIDIA GA102 whitepaper): RTX 3090 = 10,496 CUDA cores, 1,695 MHz boost, 35.6 TFLOPS FP32, 936 GB/s.
Live overload test (demo/README.md): 78% of training speed kept with the RL agent vs 54% with no agent, one run.
"""
import json
import pathlib

from manimlib import *

TL = json.loads((pathlib.Path(__file__).parent.parent / "shubham" / "timeline_v3.json").read_text())
SEC = TL["sections"]
ON, OFF, HOT = "#FFB238", "#3A4152", "#FF6B5E"
GOOD, COOL, QUARTZ = "#5BD18B", "#58C4DD", "#E9DDFF"
PANEL = "#141922"


def ln(s, l=1):
    return SEC[s - 1]["lines"][l - 1]["start"]


def label(s, size=30, color=WHITE, weight=NORMAL):
    """Text; several lines are stacked and centred. Colour is set after creation (Text ignores color=)."""
    lines = s.split("\n")
    if len(lines) == 1:
        return Text(s, font_size=size, weight=weight).set_color(color)
    return VGroup(*[Text(l, font_size=size, weight=weight) for l in lines]).arrange(DOWN, buff=0.12).set_color(color)


def node_box(text, color=GREY_B, w=2.0, h=1.0, size=24):
    box = RoundedRectangle(width=w, height=h, corner_radius=0.12, fill_color=PANEL, fill_opacity=1, stroke_color=color)
    return VGroup(box, label(text, size, color).move_to(box))


def bar(width, color, h=0.42):
    return Rectangle(width=max(width, 0.01), height=h, fill_color=color, fill_opacity=0.95, stroke_width=0)


def lamps(bits, y, x0=-1.5, size=0.75, gap=1.0):
    return VGroup(*[Square(size, fill_color=ON if b == "1" else OFF, fill_opacity=1, stroke_color=GREY_C).move_to([x0 + i * gap, y, 0])
                    for i, b in enumerate(bits)])


def gpu_card(w=5.2, h=2.4):
    body = RoundedRectangle(width=w, height=h, corner_radius=0.2, fill_color=PANEL, fill_opacity=1, stroke_color=GREY_B)
    fans = VGroup()
    for x in (-w / 4, w / 4):
        ring = Circle(radius=h * 0.36, stroke_color=GREY_B, stroke_width=3).shift(RIGHT * x)
        blades = VGroup(*[Line(ORIGIN, UP * h * 0.32, stroke_color=GREY_A, stroke_width=5).rotate(a, about_point=ORIGIN)
                          for a in np.linspace(0, TAU, 7)[:-1]]).shift(RIGHT * x)
        fans.add(VGroup(ring, blades))
    return VGroup(body, fans, label("RTX 3090", 22, GREY_A).next_to(body, DOWN, buff=0.2))


def flow(path, n=4, speed=0.5, color=COOL, size=0.07, square=False):
    """Pulses that keep running along `path` (any VMobject) for as long as they are on screen."""
    mk = (lambda: Square(size * 2, fill_color=color, fill_opacity=1, stroke_width=0)) if square else (lambda: Dot(radius=size, color=color))
    dots = VGroup(*[mk() for _ in range(n)])
    clock = {"t": 0.0}

    def upd(m, dt):
        clock["t"] += dt
        for k, d in enumerate(m):
            d.move_to(path.point_from_proportion((clock["t"] * speed + k / n) % 1))
    upd(dots, 0)
    dots.add_updater(upd)
    return dots


def ticker(fn):
    """An updater driven by its own clock: fn(mobject, t)."""
    clock = {"t": 0.0}

    def upd(m, dt):
        clock["t"] += dt
        fn(m, clock["t"])
    return upd


class Scooby2Min(Scene):
    def at(self, t):
        if t > self.time + 1e-3:
            self.wait(t - self.time)

    def play_at(self, t, *anims, run_time=0.6):
        self.at(t)
        self.play(*anims, run_time=run_time)

    def fg(self):
        return [m for m in self.mobjects if m is not self.bg]

    def clear_all(self, t, run_time=0.3):
        self.at(t)
        if self.fg():
            self.play(*[FadeOut(m) for m in self.fg()], run_time=run_time)
        for m in self.fg():
            self.remove(m)

    def starfield(self):
        rng = np.random.default_rng(7)
        pts = rng.uniform([-7.6, -4.2, 0], [7.6, 4.2, 0], size=(140, 3))
        stars = VGroup(*[Dot(p, radius=rng.uniform(0.008, 0.02), color=GREY_B) for p in pts])
        phase, speed = rng.uniform(0, TAU, 140), rng.uniform(0.6, 1.8, 140)

        def tw(m, t):
            for k, d in enumerate(m):
                d.set_opacity(0.12 + 0.22 * (0.5 + 0.5 * np.sin(t * speed[k] + phase[k])))
        stars.add_updater(ticker(tw))
        return stars

    def construct(self):
        self.bg = self.starfield()
        self.add(self.bg)
        steps = (self.s1_hook, self.s2_clock, self.s3_switches, self.s4_gpu, self.s5_memory,
                 self.s6_cluster, self.s7_scooby, self.s8_close)
        for i, step in enumerate(steps):
            step()
            nxt = SEC[i + 1]["lines"][0]["start"] if i + 1 < len(SEC) else TL["total"]
            if self.time > nxt + 0.05:
                print(f"DRIFT section {i + 1}: ends {self.time:.2f}s, next starts {nxt:.2f}s")
        self.at(TL["total"])

    # 1 ---------------------------------------------------------------- hook
    def s1_hook(self):
        card = gpu_card().shift(UP * 0.7)
        self.play_at(ln(1, 1), FadeIn(card, scale=0.9), run_time=0.6)
        for fan in card[1]:
            fan[1].add_updater(lambda m, dt, ring=fan[0]: m.rotate(dt * 5, about_point=ring.get_center()))
        n = ValueTracker(0)
        big = always_redraw(lambda: label(f"{int(n.get_value())} trillion", 64, ON, BOLD).move_to(card.get_bottom() + DOWN * 1.0))
        unit = label("calculations a second", 28, GREY_A).move_to(card.get_bottom() + DOWN * 1.65)
        self.add(big)
        self.play(n.animate.set_value(35), FadeIn(unit), run_time=1.1, rate_func=rush_from)
        self.remove(big)
        big = label("35 trillion", 64, ON, BOLD).move_to(card.get_bottom() + DOWN * 1.0)
        self.add(big)
        self.play(Indicate(big, color=WHITE, scale_factor=1.08), run_time=0.5)
        self.play_at(ln(1, 2), FadeOut(big), FadeOut(unit), card.animate.scale(0.5).to_edge(UP, buff=0.4), run_time=0.5)
        base = LEFT * 3.0 + DOWN * 0.8
        paper = bar(7, ON).move_to(base, aligned_edge=LEFT)
        real = bar(2.4, GREY_B).move_to(base + DOWN * 0.9, aligned_edge=LEFT)
        pl = label("rated", 24, GREY_A).next_to(paper, LEFT, buff=0.25)
        rl = label("real AI training", 24, GREY_A).next_to(real, LEFT, buff=0.25)
        self.play(GrowFromEdge(paper, LEFT), FadeIn(pl), GrowFromEdge(real, LEFT), FadeIn(rl), run_time=0.8)
        self.at(ln(1, 3))
        q = label("why?", 64, HOT, BOLD).next_to(real, RIGHT, buff=1.0)
        self.play(FadeIn(q, scale=1.4), run_time=0.35)
        self.play(*[FadeOut(m) for m in (paper, real, pl, rl, q)], run_time=0.3)
        # camera dive into the card, past the fans, to the crystal that clocks it
        self.play(self.frame.animate.move_to(card[0].get_center()).scale(0.06), run_time=1.0, rate_func=rush_into)
        for fan in card[1]:
            fan[1].clear_updaters()
        self.remove(card)
        self.frame.to_default_state()
        dot = Dot(radius=0.06, color=QUARTZ)
        self.play(FadeIn(dot, scale=4), run_time=0.3)
        self.play(dot.animate.scale(6), run_time=0.4)

    # 2 ---------------------------------------------------------------- the heartbeat
    def s2_clock(self):
        self.clear_all(ln(2, 1))
        crystal = RegularPolygon(6, fill_color=QUARTZ, fill_opacity=0.25, stroke_color=QUARTZ, stroke_width=3).scale(0.85).shift(LEFT * 4.8 + UP * 0.3)
        cl = label("quartz crystal", 22, QUARTZ).next_to(crystal, DOWN, buff=0.25)
        crystal.add_updater(ticker(lambda m, t: m.set_width(1.48 + 0.06 * np.sin(t * 30))))
        sine = FunctionGraph(lambda x: 0.45 * np.sin(3 * x), x_range=[-3.2, 0.4, 0.02], color=QUARTZ).shift(UP * 0.3)
        sl = label("perfectly steady", 20, GREY_A).next_to(sine, DOWN, buff=0.3)
        self.play(FadeIn(crystal, scale=0.6), FadeIn(cl), run_time=0.5)
        self.play(ShowCreation(sine), FadeIn(sl), run_time=1.1)
        self.add(flow(sine, n=2, speed=0.45, color=WHITE, size=0.06))
        pll = node_box("circuit\n× multiplies", COOL, 1.9, 1.2, 22).shift(RIGHT * 1.7 + UP * 0.3)
        a1 = Arrow(sine.get_right(), pll.get_left(), buff=0.15, stroke_color=GREY_B)
        self.play_at(ln(2, 2), GrowArrow(a1), FadeIn(pll), run_time=0.5)
        pts, x, y0, y1 = [], 2.9, -0.15, 0.75
        for _ in range(12):
            pts += [[x, y0, 0], [x, y1, 0], [x + 0.12, y1, 0], [x + 0.12, y0, 0]]
            x += 0.24
        pts.append([x, y0, 0])
        sq = VMobject().set_points_as_corners(pts).set_stroke(ON, 3)
        self.play(ShowCreation(sq), run_time=0.8)
        self.add(flow(sq, n=3, speed=0.35, color=WHITE, size=0.06))
        hz = label("1.7 billion cycles per second", 42, ON, BOLD).to_edge(DOWN, buff=1.0)
        self.play(Write(hz), run_time=0.9)
        heart = label("the heartbeat of the chip", 28, WHITE).next_to(hz, DOWN, buff=0.25)
        ring = Circle(radius=0.3, stroke_color=ON, stroke_width=4).move_to(sq)

        def beat(m, t):
            p = (t * 1.6) % 1
            m.set_width(0.6 + 3.4 * p).set_stroke(opacity=(1 - p) * 0.8).move_to(sq)
        ring.add_updater(ticker(beat))
        self.play(FadeIn(heart), FadeIn(ring), run_time=0.4)

    # 3 ---------------------------------------------------------------- switches that add
    def s3_switches(self):
        self.clear_all(ln(3, 1))
        sw = VGroup(*[Square(0.32, fill_color=OFF, fill_opacity=1, stroke_width=0) for _ in range(16 * 6)]).arrange_in_grid(6, 16, buff=0.08)
        cap = label("billions of tiny switches", 30, ON, BOLD).next_to(sw, UP, buff=0.5)
        self.play(FadeIn(sw), FadeIn(cap), run_time=0.4)
        rng = np.random.default_rng(3)
        ph = rng.uniform(0, TAU, len(sw))
        sw.add_updater(ticker(lambda m, t: [s.set_fill(ON if np.sin(t * 9 + ph[k]) > 0.35 else OFF) for k, s in enumerate(m)]))
        self.play_at(ln(3, 2), FadeOut(sw), FadeOut(cap), run_time=0.3)
        self.remove(sw)
        place = VGroup(*[label(s, 24, GREY_A).move_to([-1.5 + i, 2.45, 0]) for i, s in enumerate("8421")])
        A, B = lamps("0101", 1.2), lamps("0011", 0.1)
        nA = label("5", 44, WHITE, BOLD).next_to(A, LEFT, buff=0.6)
        nB = label("+ 3", 44, WHITE, BOLD).next_to(B, LEFT, buff=0.6)
        rule = Line([-2.3, -0.5, 0], [2.0, -0.5, 0], stroke_color=GREY_B)
        self.play(FadeIn(place), FadeIn(A), FadeIn(nA), FadeIn(B), FadeIn(nB), ShowCreation(rule), run_time=0.5)
        S = lamps("1000", -1.2)
        bits = VGroup(*[label(c, 40, BLACK if c == "1" else ON, BOLD).move_to(S[i]) for i, c in enumerate("1000")])
        # add like on paper: right to left, the carry hops one column left each time
        carry = None
        for i in (3, 2, 1, 0):
            col = VGroup(A[i], B[i])
            anims = [FadeIn(VGroup(S[i], bits[i]), shift=DOWN * 0.2), Indicate(col, color=WHITE, scale_factor=1.05)]
            if carry is not None:
                anims.append(FadeOut(carry))
            self.play(*anims, run_time=0.32)
            if i > 0:
                carry = label("1", 24, ON, BOLD).move_to([-1.5 + i, 1.85, 0])
                carry.generate_target()
                carry.target.move_to([-1.5 + i - 1, 1.85, 0])
                self.play(MoveToTarget(carry, path_arc=-PI / 2), run_time=0.22)
        eight = label("= 8", 60, GOOD, BOLD).next_to(S, RIGHT, buff=0.7)
        self.play(FadeIn(eight, scale=1.4), Flash(eight, color=GOOD), run_time=0.45)

    # 4 ---------------------------------------------------------------- thousands at once
    def s4_gpu(self):
        self.clear_all(ln(4, 1))
        gpu = VGroup(*[Square(0.13, fill_color=OFF, fill_opacity=1, stroke_width=0) for _ in range(40 * 16)]).arrange_in_grid(16, 40, buff=0.05).shift(UP * 0.4)
        cap = label("10,496 cores at once", 40, ON, BOLD).next_to(gpu, DOWN, buff=0.5)
        self.play(FadeIn(gpu), run_time=0.3)
        self.play(LaggedStart(*[s.animate.set_fill(ON) for s in gpu], lag_ratio=0.0015), FadeIn(cap), run_time=1.3)
        xs = np.array([s.get_center()[0] for s in gpu])
        ys = np.array([s.get_center()[1] for s in gpu])

        def wave(m, t):
            for k, s in enumerate(m):
                a = 0.5 + 0.5 * np.sin(1.6 * xs[k] + 0.8 * ys[k] - t * 7)
                s.set_fill(interpolate_color(ON, WHITE, a ** 6))
        gpu.add_updater(ticker(wave))
        self.play_at(ln(4, 2), FadeOut(gpu), FadeOut(cap), run_time=0.3)
        self.remove(gpu)

        def grid(r, c, color, s=0.36):
            return VGroup(*[Square(s, fill_color=color, fill_opacity=0.8, stroke_color=BLACK, stroke_width=1) for _ in range(r * c)]).arrange_in_grid(r, c, buff=0)
        A, B, C = grid(5, 6, COOL), grid(6, 5, QUARTZ), grid(5, 5, OFF)
        row = VGroup(A, label("×", 44), B, label("=", 44), C).arrange(RIGHT, buff=0.45).shift(UP * 0.3)
        mar = label("multiply · add · repeat", 28, GREY_A).next_to(row, UP, buff=0.5)
        self.play(FadeIn(row), FadeIn(mar), run_time=0.4)
        # one answer cell = one row of A times one column of B
        for i, j in ((0, 0), (2, 3), (4, 1)):
            rr = SurroundingRectangle(VGroup(*A[i * 6:(i + 1) * 6]), color=WHITE, buff=0.03)
            cr = SurroundingRectangle(VGroup(*[B[r * 5 + j] for r in range(6)]), color=WHITE, buff=0.03)
            self.play(ShowCreation(rr), ShowCreation(cr), run_time=0.22)
            self.play(C[i * 5 + j].animate.set_fill(ON, 1), FadeOut(rr), FadeOut(cr), run_time=0.2)
        self.play(LaggedStart(*[s.animate.set_fill(ON) for s in C], lag_ratio=0.03), run_time=0.8)
        eng = label("matrix multiplication: the engine of every neural network", 28, WHITE, BOLD).next_to(row, DOWN, buff=0.6)
        self.play(FadeIn(eng, shift=UP * 0.2), run_time=0.45)

    # 5 ---------------------------------------------------------------- the memory wall
    def s5_memory(self):
        self.clear_all(ln(5, 1))
        mem = node_box("memory", COOL, 2.6, 1.8, 28).shift(LEFT * 4.4)
        cores = VGroup(*[Square(0.26, fill_color=OFF, fill_opacity=1, stroke_width=0) for _ in range(48)]).arrange_in_grid(6, 8, buff=0.06).shift(RIGHT * 3.8)
        pipe = Line(mem.get_right(), cores.get_left() + LEFT * 0.2, stroke_color=GREY_B, stroke_width=10)
        cap = label("the maths runs only when the data arrives", 28, WHITE).to_edge(UP, buff=0.6)
        self.play(FadeIn(mem), FadeIn(cores), ShowCreation(pipe), FadeIn(cap), run_time=0.6)
        self.add(flow(pipe, n=5, speed=0.42, color=COOL, size=0.09, square=True))
        rng = np.random.default_rng(5)
        ph = rng.uniform(0, TAU, len(cores))
        cores.add_updater(ticker(lambda m, t: [c.set_fill(ON if np.sin(t * 5 + ph[k]) > 0.93 else OFF) for k, c in enumerate(m)]))
        bw = label("936 GB a second", 32, COOL, BOLD).next_to(pipe, UP, buff=0.25)
        self.play_at(ln(5, 2), FadeIn(bw), run_time=0.4)
        wait = label("the cores still wait", 30, HOT, BOLD).next_to(cores, DOWN, buff=0.4)
        self.play(FadeIn(wait, shift=UP * 0.15), run_time=0.4)

    # 6 ---------------------------------------------------------------- many identical GPUs
    def s6_cluster(self):
        self.clear_all(ln(6, 1))
        boxes = VGroup(*[node_box(f"RTX 3090\n#{i+1}", GREY_B, 1.7, 1.0, 20) for i in range(4)]).arrange(RIGHT, buff=1.2).shift(UP * 1.2)
        links = VGroup(*[Line(boxes[i].get_right(), boxes[i + 1].get_left(), stroke_color=GREY_C, stroke_width=4) for i in range(3)])
        cap = label("many identical GPUs, one model", 28, WHITE).to_edge(UP, buff=0.5)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in boxes], lag_ratio=0.2), ShowCreation(links), FadeIn(cap), run_time=0.9)
        fast = [flow(links[i], n=2, speed=1.3, color=COOL, size=0.06) for i in (0, 2)]
        slow = flow(links[1], n=2, speed=1.3, color=COOL, size=0.06)
        self.add(*fast, slow)
        tracks = VGroup(*[Rectangle(width=1.9, height=0.22, stroke_color=GREY_D).next_to(b, DOWN, buff=0.45) for b in boxes])
        prog = [ValueTracker(0.0) for _ in range(4)]
        bars = VGroup(*[always_redraw(lambda i=i: Rectangle(width=max(1.9 * prog[i].get_value(), 0.01), height=0.22, fill_color=GOOD,
                                                            fill_opacity=1, stroke_width=0).move_to(tracks[i].get_left(), aligned_edge=LEFT)) for i in range(4)])
        self.add(tracks, bars)
        self.play(*[p.animate.set_value(0.3) for p in prog], run_time=0.6)
        self.at(ln(6, 2))
        # hot: heat shimmer rises off GPU 1
        waves = VGroup(*[FunctionGraph(lambda x: 0.06 * np.sin(12 * x), x_range=[-0.25, 0.25, 0.02], color=HOT) for _ in range(3)])

        def rise(m, t):
            for k, w in enumerate(m):
                p = (t * 0.8 + k / 3) % 1
                w.move_to(boxes[0].get_top() + UP * (0.15 + 0.6 * p) + RIGHT * (k - 1) * 0.35).set_stroke(opacity=1 - p)
        waves.add_updater(ticker(rise))
        hot = label("hot · slower clock", 20, HOT).next_to(tracks[0], DOWN, buff=0.2)
        self.play(boxes[0][0].animate.set_stroke(HOT, 4), FadeIn(hot), FadeIn(waves), run_time=0.4)
        # lag: the middle link turns red and its data crawls
        slow.clear_updaters()
        self.remove(slow)
        crawl = flow(links[1], n=2, speed=0.18, color=HOT, size=0.06)
        lag = label("link lags", 20, HOT).next_to(links[1], UP, buff=0.15)
        self.play(links[1].animate.set_stroke(HOT, 4), FadeIn(lag), FadeIn(crawl), run_time=0.4)
        # crash: GPU 4 shakes, then goes dark
        cross = VGroup(Line(UL, DR), Line(UR, DL)).set_stroke(HOT, 6).scale(0.45).move_to(boxes[3])
        crash = label("crash", 20, HOT).next_to(tracks[3], DOWN, buff=0.2)
        self.play(WiggleOutThenIn(boxes[3]), run_time=0.4)
        self.play(ShowCreation(cross), boxes[3].animate.set_opacity(0.35), FadeIn(crash), run_time=0.35)
        self.at(ln(6, 3))
        waits = VGroup(*[label("waiting", 20, GREY_A).next_to(tracks[i], DOWN, buff=0.2) for i in (1, 2)])
        self.play(prog[1].animate.set_value(0.4), prog[2].animate.set_value(0.4), FadeIn(waits), run_time=0.8)
        stop = label("every other GPU stops and waits", 30, HOT, BOLD).to_edge(DOWN, buff=0.6)
        self.play(FadeIn(stop, shift=UP * 0.2), *[fl.animate.set_opacity(0.25) for fl in fast], run_time=0.4)

    # 7 ---------------------------------------------------------------- climax: SCOOBY
    def s7_scooby(self):
        self.at(ln(7, 1))
        flash = FullScreenRectangle(fill_color=ON, fill_opacity=1, stroke_width=0)
        self.play(*[FadeOut(m) for m in self.fg()], FadeIn(flash), run_time=0.25)
        for m in self.fg():
            if m is not flash:
                self.remove(m)
        letters = VGroup(*[label(c, 120, ON, BOLD) for c in "SCOOBY"]).arrange(RIGHT, buff=0.14).shift(UP * 0.8)
        self.play(FadeOut(flash), LaggedStart(*[FadeIn(l, shift=DOWN * 0.5, scale=1.3) for l in letters], lag_ratio=0.1), run_time=1.0)
        shine = letters.copy().set_fill(opacity=0).set_stroke(WHITE, 3)
        acr = label("Self-Correcting Orchestrator Optimizing Batch Yield", 30, WHITE).next_to(letters, DOWN, buff=0.5)
        self.play(Write(acr), ShowPassingFlash(shine, time_width=0.35), run_time=1.2)

        self.play_at(ln(7, 2), VGroup(letters, acr).animate.scale(0.4).to_edge(UP, buff=0.25), run_time=0.5)
        agent = node_box("recovery agent\nreinforcement learning", GOOD, 4.0, 1.1, 22).shift(UP * 1.6)
        self.play(FadeIn(agent, scale=0.9), run_time=0.4)
        gpus = VGroup(*[node_box(f"RTX 3090\n#{i+1}", GREY_B, 1.7, 1.0, 20) for i in range(4)]).arrange(RIGHT, buff=0.7).shift(DOWN * 0.6)
        eyes = VGroup(*[Line(agent.get_bottom(), g.get_top(), stroke_color=GOOD, stroke_width=2, stroke_opacity=0.5) for g in gpus])
        scans = VGroup(*[flow(e, n=1, speed=0.9, color=GOOD, size=0.06) for e in eyes])
        self.play(FadeIn(gpus), ShowCreation(eyes), run_time=0.6)
        self.add(scans)
        work = VGroup(*[VGroup(*[Square(0.18, fill_color=COOL, fill_opacity=1, stroke_width=0) for _ in range(3)]).arrange(RIGHT, buff=0.06).next_to(g, DOWN, buff=0.3) for g in gpus])
        self.play(FadeIn(work), run_time=0.3)
        self.play(gpus[2][0].animate.set_stroke(HOT, 4), gpus[2][1].animate.set_color(HOT), WiggleOutThenIn(gpus[2]), run_time=0.5)
        for k, j in ((0, 1), (1, 3), (2, 0)):
            work[2][k].generate_target()
            work[2][k].target.next_to(work[j], RIGHT, buff=0.06)
        self.play(*[MoveToTarget(work[2][k], path_arc=-PI / 2) for k in range(3)], gpus[2].animate.set_opacity(0.3), run_time=0.9)
        back = label("healthy again", 20, GOOD).next_to(gpus[2], DOWN, buff=0.35)
        self.play(gpus[2].animate.set_opacity(1), run_time=0.3)
        self.play(gpus[2][0].animate.set_stroke(GOOD, 4), gpus[2][1].animate.set_color(GOOD), FadeIn(back), run_time=0.4)

        self.play_at(ln(7, 3), *[FadeOut(m) for m in (gpus, eyes, scans, work, back)], agent.animate.scale(0.8).shift(UP * 0.2), run_time=0.4)
        self.remove(scans)
        ttl = label("first live overload test", 26, WHITE, BOLD).shift(UP * 0.3)
        base = LEFT * 2.2 + DOWN * 0.6
        w = bar(5.0 * 0.78, GOOD).move_to(base, aligned_edge=LEFT)
        wo = bar(5.0 * 0.54, HOT).move_to(base + DOWN * 0.8, aligned_edge=LEFT)
        wl = label("with the agent", 22, GREY_A).next_to(w, LEFT, buff=0.3)
        wol = label("without it", 22, GREY_A).next_to(wo, LEFT, buff=0.3)
        wv = label("78% of its speed", 24, GOOD, BOLD).next_to(w, RIGHT, buff=0.25)
        wov = label("54%", 24, HOT, BOLD).next_to(wo, RIGHT, buff=0.25)
        self.play(FadeIn(ttl), run_time=0.3)
        self.play(GrowFromEdge(w, LEFT), FadeIn(wl), FadeIn(wv, shift=LEFT * 0.2), run_time=0.7)
        self.play(GrowFromEdge(wo, LEFT), FadeIn(wol), FadeIn(wov, shift=LEFT * 0.2), run_time=0.7)
        self.play(Indicate(wv, color=WHITE), run_time=0.5)

        self.play_at(ln(7, 4), *[FadeOut(m) for m in (ttl, w, wo, wl, wol, wv, wov)], agent.animate.shift(LEFT * 3.3), run_time=0.4)
        ker = node_box("kernel agent\nnext", COOL, 4.0, 1.1, 22).move_to(agent).shift(RIGHT * 6.6)
        slow = node_box("slowest\nGPU code", HOT, 2.4, 1.6, 22).move_to(RIGHT * 1.4 + DOWN * 0.9)
        fast = node_box("faster\nkernels", GOOD, 2.4, 1.6, 22).move_to(RIGHT * 5.0 + DOWN * 0.9)
        code = VGroup(*[Rectangle(width=w_, height=0.07, fill_color=HOT, fill_opacity=0.8, stroke_width=0)
                        for w_ in (1.6, 1.2, 1.8, 1.0, 1.5, 1.3)]).arrange(DOWN, buff=0.09, aligned_edge=LEFT).next_to(slow, DOWN, buff=0.25)
        tight = VGroup(*[Rectangle(width=w_, height=0.07, fill_color=GOOD, fill_opacity=0.9, stroke_width=0)
                         for w_ in (1.4, 1.1)]).arrange(DOWN, buff=0.09, aligned_edge=LEFT).next_to(fast, DOWN, buff=0.25)
        self.play(FadeIn(ker, shift=LEFT * 0.3), run_time=0.4)
        self.play(FadeIn(slow), LaggedStart(*[GrowFromEdge(c, LEFT) for c in code], lag_ratio=0.15), run_time=0.6)
        arr = Arrow(slow.get_right(), fast.get_left(), buff=0.12, stroke_color=COOL)
        self.play(GrowArrow(arr), FadeIn(fast), ReplacementTransform(code.copy(), tight), run_time=0.9)
        self.add(flow(arr, n=2, speed=0.8, color=COOL, size=0.05))

    # 8 ---------------------------------------------------------------- the real race
    def s8_close(self):
        self.clear_all(ln(8, 1))
        base = LEFT * 3.0
        paper = bar(7, ON).move_to(base + UP * 0.6, aligned_edge=LEFT)
        real = bar(2.4, GREY_B).move_to(base + DOWN * 0.3, aligned_edge=LEFT)
        pl = label("how fast a chip can calculate", 22, GREY_A).next_to(paper, UP, buff=0.15).align_to(paper, LEFT)
        rl = label("how close we get in the real world", 22, GREY_A).next_to(real, DOWN, buff=0.15).align_to(real, LEFT)
        self.play(GrowFromEdge(paper, LEFT), FadeIn(pl), run_time=0.6)
        self.play_at(ln(8, 2), GrowFromEdge(real, LEFT), FadeIn(rl), run_time=0.5)
        self.play(Transform(real, bar(6.3, GOOD).move_to(real, aligned_edge=LEFT)), run_time=1.3)
        self.play_at(ln(8, 3), *[FadeOut(m) for m in (paper, real, pl, rl)], run_time=0.3)
        name = label("SCOOBY", 120, ON, BOLD).shift(UP * 0.4)
        tag = label("making every GPU count", 38, WHITE).next_to(name, DOWN, buff=0.4)
        # circuit traces grow out of the name, pulses run along them
        traces = VGroup()
        for sx in (-1, 1):
            for k, dy in enumerate((-0.9, 0.0, 0.9)):
                x0 = name.get_edge_center(RIGHT if sx > 0 else LEFT)[0] + sx * 0.3
                y0 = name.get_center()[1] + dy * 0.45
                pts = [[x0, y0, 0], [x0 + sx * (0.6 + 0.3 * k), y0, 0], [x0 + sx * (1.0 + 0.3 * k), y0 + dy * 0.9, 0], [sx * 7.2, y0 + dy * 0.9, 0]]
                traces.add(VMobject().set_points_as_corners(pts).set_stroke(ON, 2, opacity=0.5))
        self.play(FadeIn(name, scale=0.8), LaggedStart(*[ShowCreation(t_) for t_ in traces], lag_ratio=0.08), run_time=0.8)
        self.add(*[flow(t_, n=1, speed=0.6, color=ON, size=0.05) for t_ in traces])
        self.play(FadeIn(tag, shift=UP * 0.2), Flash(name, color=ON, line_length=0.4, flash_radius=2.2), run_time=0.6)
