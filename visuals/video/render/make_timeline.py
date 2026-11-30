"""
Build timeline.json (beat start/end times) and one voice track from one audio clip per beat.

    python3 make_timeline.py scratch          # macOS `say` scratch voice, one clip per paragraph
    python3 make_timeline.py clips DIR        # use DIR/b01.wav ... b13.wav (e.g. the cloned voice)

Each paragraph of ../narration.txt is one beat. Clips are laid end to end with a short gap,
so every shot boundary comes from real audio lengths, not from guesses.
"""
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).parent
LEAD, GAP, TAIL = 0.3, 0.3, 1.4          # seconds before the first beat, between beats, after the last


def duration(f):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)]).decode())


def main():
    paras = [p.strip() for p in (HERE.parent / "narration.txt").read_text().split("\n\n") if p.strip()]
    mode = sys.argv[1]
    if mode == "scratch":
        out = HERE / "scratch"
        out.mkdir(exist_ok=True)
        for f in out.glob("b*.aiff"):
            f.unlink()
        clips = []
        for i, p in enumerate(paras, 1):
            f = out / f"b{i:02d}.aiff"
            subprocess.run(["say", "-v", "Rishi", "-r", "182", "-o", str(f), p], check=True)
            clips.append(f)
        track = out / "scratch_vo.wav"
    else:
        d = pathlib.Path(sys.argv[2])
        clips = [d / f"b{i:02d}.wav" for i in range(1, len(paras) + 1)]
        track = d / "voice.wav"
    assert len(clips) == len(paras), (len(clips), len(paras))

    t, beats, starts = LEAD, [], []
    for i, (f, p) in enumerate(zip(clips, paras), 1):
        d = duration(f)
        beats.append({"beat": i, "start": round(t, 3), "end": round(t + d, 3), "text": p})
        starts.append(t)
        t += d + GAP
    total = round(t - GAP + TAIL, 3)
    json.dump({"total": total, "beats": beats}, open(HERE / "timeline.json", "w"), indent=1)

    inputs, filt = [], []
    for k, (f, st) in enumerate(zip(clips, starts)):
        inputs += ["-i", str(f)]
        filt.append(f"[{k}:a]aresample=44100,adelay={int(st * 1000)}|{int(st * 1000)}[a{k}]")
    mix = "".join(f"[a{k}]" for k in range(len(clips))) + f"amix=inputs={len(clips)}:normalize=0,apad,atrim=0:{total}[out]"
    subprocess.run(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(filt) + ";" + mix,
                    "-map", "[out]", "-ar", "44100", "-ac", "1", str(track)], check=True)
    for b in beats:
        print(f"beat {b['beat']:2d}  {b['start']:6.1f}–{b['end']:6.1f}s  {b['text'][:48]}")
    print(f"total {total:.1f} s  →  {track}")


if __name__ == "__main__":
    main()
