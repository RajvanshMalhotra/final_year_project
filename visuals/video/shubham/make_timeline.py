"""timeline_v3.json (exact start/end of every spoken line) + voice.wav, from lines/sNN_MM.wav."""
import json, os, pathlib, subprocess

HERE = pathlib.Path(__file__).parent
LEAD, PAUSE, GAP, TAIL = 0.4, 0.22, 0.55, 2.0
import sys
LINES = HERE / (sys.argv[1] if len(sys.argv) > 1 else "lines")   # seconds: before first line, between lines, between sections, after last

def dur(f):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)]))

sections = [[l.strip() for l in s.splitlines() if l.strip()] for s in (HERE.parent / os.environ.get("SCRIPT", "narration_v3_spoken.txt")).read_text().split("\n\n") if s.strip()]
t, out, clips = LEAD, [], []
for si, lines in enumerate(sections, 1):
    sec = {"start": round(t, 3), "lines": []}
    for li, text in enumerate(lines, 1):
        f = LINES / f"s{si:02d}_{li:02d}.wav"
        d = dur(f)
        sec["lines"].append({"start": round(t, 3), "end": round(t + d, 3), "text": text})
        clips.append((f, t))
        t += d + PAUSE
    t += GAP - PAUSE
    sec["end"] = round(t, 3)
    out.append(sec)
total = round(t - GAP + TAIL, 3)
json.dump({"total": total, "sections": out}, open(HERE / "timeline_v3.json", "w"), indent=1)

ins, filt = [], []
for k, (f, st) in enumerate(clips):
    ins += ["-i", str(f)]
    filt.append(f"[{k}:a]aresample=44100,adelay={int(st*1000)}|{int(st*1000)}[a{k}]")
mix = "".join(f"[a{k}]" for k in range(len(clips))) + f"amix=inputs={len(clips)}:normalize=0,apad,atrim=0:{total}[out]"
subprocess.run(["ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", ";".join(filt) + ";" + mix, "-map", "[out]", "-ar", "44100", "-ac", "1", str(HERE / "voice.wav")], check=True)
for i, s in enumerate(out, 1):
    print(f"section {i}: {s['start']:6.1f}–{s['end']:6.1f}s  ({len(s['lines'])} lines)")
print(f"total {total:.1f}s")
