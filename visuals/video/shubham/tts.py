"""Narration in Gnani Vachana's preset "Shubham" voice (timbre-v3.0).
One request per line of ../narration_v3_spoken.txt (blank line = new section).
Lines are joined per section with short pauses -> sNN.wav. The key is read from ~/.gnani_key and never printed."""
import os, pathlib, subprocess, sys, time, requests

HERE = pathlib.Path(__file__).parent
KEY = (pathlib.Path.home() / ".gnani_key").read_text().strip()
URL = "https://api.vachana.ai/api/v1/tts/inference"
SR, PAUSE = 44100, 0.22
SPEED = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
LINES = HERE / (sys.argv[2] if len(sys.argv) > 2 else "lines")

def tts(text, out):
    if out.exists(): return
    for attempt in range(8):
        r = requests.post(URL, timeout=120, headers={"Content-Type": "application/json", "X-API-Key-ID": KEY}, json={
            "text": text, "voice": "Shubham", "model": "timbre-v3.0", "language": "en-IN", "speed": SPEED,
            "audio_config": {"sample_rate": SR, "num_channels": 1, "sample_width": 2, "encoding": "linear_pcm", "container": "wav"}})
        if r.status_code == 200 and r.content[:4] == b"RIFF":
            out.write_bytes(r.content); return
        print(f"  HTTP {r.status_code} {r.text[:160]}", file=sys.stderr)
        if r.status_code in (429, 500, 502, 503, 504): time.sleep(2 * (attempt + 1)); continue
        sys.exit(1)
    sys.exit("gave up: " + text[:40])

sections = [[l.strip() for l in s.splitlines() if l.strip()] for s in (HERE.parent / os.environ.get("SCRIPT", "narration_v3_spoken.txt")).read_text().split("\n\n") if s.strip()]
(LINES).mkdir(exist_ok=True)
silence = LINES / "pause.wav"
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=mono", "-t", str(PAUSE), str(silence)], check=True)
for si, lines in enumerate(sections, 1):
    parts = []
    for li, text in enumerate(lines, 1):
        f = LINES / f"s{si:02d}_{li:02d}.wav"
        tts(text, f); parts += [f, silence]
    lst = LINES / f"s{si:02d}.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts[:-1]))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-ar", str(SR), "-ac", "1", str(LINES / f"s{si:02d}.wav")], check=True)
    print(f"section {si}: {len(lines)} lines")
