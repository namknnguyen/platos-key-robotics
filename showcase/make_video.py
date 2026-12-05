"""SUPERSEDED for the video: the submission film is FINAL/platos_key_film.mp4 (showcase/film/make_film.py, no voice).
Still used to render the slide PNGs in showcase/video/slides/ for deck.pptx.
Draft 3-minute submission video: deck slides + demo clips + synthetic narration (macOS `say`).
Every spoken number is copied from REPORT.md (see showcase/SUBMISSION.md for the script).
usage: python3 showcase/make_video.py   ->  showcase/video/platos_key_3min.mp4, showcase/video/slides/*.png"""
import os, re, subprocess, json, html, shutil

S = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(S)
V = os.path.join(S, "video"); SL = os.path.join(V, "slides"); TMP = os.path.join(V, "_tmp")
for d in (V, SL, TMP): os.makedirs(d, exist_ok=True)
FF = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"; FP = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
CHROME = os.path.expanduser("~/Library/Caches/ms-playwright/chromium_headless_shell-1254/chrome-headless-shell-mac-arm64/chrome-headless-shell")
VOICE, RATE, W, H = "Samantha", 178, 1920, 1080
run = lambda *a: subprocess.run(a, check=True, capture_output=True)


def shot(url, out):
    run(CHROME, "--headless", "--disable-gpu", "--hide-scrollbars", f"--window-size={W},{H}", "--virtual-time-budget=3000",
        f"--screenshot={out}", url)


# 1. slides -> PNG
deck = "file://" + os.path.join(S, "deck.html")
n = len(re.findall(r'<section class="slide"', open(os.path.join(S, "deck.html")).read()))
for i in range(1, n + 1):
    shot(f"{deck}?clean#{i}", os.path.join(SL, f"slide_{i:02d}.png"))

# 2. console card from the recorded live-demo run (absolute path redacted)
con = open(os.path.join(ROOT, "demo", "final", "console.txt")).read()
con = re.sub(r"-> /.*?/demo/out/", "-> demo/out/", con)
card = os.path.join(TMP, "console.html")
open(card, "w").write(f"""<!DOCTYPE html><html><body style="margin:0;background:#111;color:#e8e8e8;font:26px/1.45 ui-monospace,Menlo,monospace">
<div style="padding:60px 70px"><div style="color:#8ab4f8;margin-bottom:24px">$ python3 demo/bring_up_new_robot.py --links 0.55,0.5,0.45,0.3 --base=-0.75,0.6 --theta -0.6 --modality heat</div>
<pre style="white-space:pre-wrap;margin:0;font:inherit">{html.escape(con)}</pre>
<div style="color:#9c9c9c;margin-top:24px;font-size:20px">Recorded run, demo/final/console.txt (one run, descriptive)</div></div></body></html>""")
shot("file://" + card, os.path.join(SL, "console.png"))

# 3. segments: (visual, narration). visual = slide png or clip mp4
slide = lambda i: os.path.join(SL, f"slide_{i:02d}.png")
clip = lambda f: os.path.join(S, "videos", f)
SEG = [
    (slide(1), "Plato's Key for robots."),
    (slide(2), "Every robot has different joints, sensors and physics. So everything a robot learns, where the goal is worth "
               "going and where the hazards are, is locked inside its own body. When new hardware arrives, the new robot "
               "learns it all again, through its own failures. What breaks at robot 100? Everything robot 1 already knew."),
    (slide(3), "Ten days ago, language model researchers showed Plato's Key: two different AI models store a fact so similarly "
               "that one rotation moves it from one model into the other. We asked: is that true for robot world models? "
               "Do different bodies learn the same world, up to a rotation?"),
    (os.path.join(SL, "console.png"), "Here is a robot that never existed: four links and a heat-map sensor. It plays randomly, "
               "with no rewards and no labels, and trains its own world model. It runs a short calibration routine. One rotation, "
               "computed in about a millisecond, keys it into the fleet, and a label-free gate says deploy."),
    (clip("new_robot_heatmap_keyed_vs_random.mp4"), "Left, with the key, it steers around the hot plate and succeeds in 67 percent "
               "of episodes. Right, the same robot with a random rotation: zero."),
    (slide(4), "Across six arms with different joints and sensors, one rotation beat both controls in 60 of 60 pre-registered "
               "tests, and in 12 of 12 on real arm kinematics."),
    (slide(5), "With zero task labels, keyed robots succeed in 67.1 percent of episodes, against 35.5 percent for a straight-line "
               "controller that knows the goal."),
    (slide(6), "And they fail less: they touch the hazard in 12.5 percent of episodes, instead of 62.1 percent."),
    (slide(8), "On Antioch, we generated twenty random robot designs. The gate cleared nineteen, and all nineteen beat both baselines."),
    (clip("panda_3d_key_avoids_hazard.mp4"), "On real Franka Panda kinematics, the keyed arm steers around the hazard where the straight line touches it. "
               "Over two seeds it reached 69.3 percent, better than the Panda's own fully labelled model."),
    (slide(9), "The key is worth about 300 of a robot's own labels, and after only 25 practice runs, it beats the robot's own "
               "labelled experience."),
    (slide(10), "We built all of this today: the pipeline, pre-registered experiments on fresh seeds, four research lanes, and "
                "112 automated checks that tie every number to the run that produced it."),
    (slide(11), "Every robot you train leaves a key behind."),
]
dur = lambda f: float(subprocess.run([FP, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f], capture_output=True, text=True).stdout)
parts, total, log = [], 0.0, []
for k, (vis, text) in enumerate(SEG):
    a = os.path.join(TMP, f"n{k:02d}.aiff"); run("say", "-v", VOICE, "-r", str(RATE), "-o", a, text)
    na = dur(a); vid_d = dur(vis) if vis.endswith(".mp4") else 0
    d = max(na + 0.8, vid_d if vis.endswith(".mp4") and vid_d < 22 else 0, 2.5)
    out = os.path.join(TMP, f"seg{k:02d}.mp4")
    fit = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=white,fps=30,format=yuv420p"
    src = ["-loop", "1", "-i", vis] if vis.endswith(".png") else ["-stream_loop", "-1", "-i", vis]
    run(FF, "-y", "-loglevel", "error", *src, "-i", a, "-filter_complex", f"[0:v]{fit}[v];[1:a]apad,aresample=48000[a]",
        "-map", "[v]", "-map", "[a]", "-t", f"{d:.2f}", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
        "-c:a", "aac", "-b:a", "160k", "-ac", "2", out)
    parts.append(out); total += d; log.append(dict(seg=k, visual=os.path.relpath(vis, S), seconds=round(d, 2), text=text))
lst = os.path.join(TMP, "list.txt"); open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
final = os.path.join(V, "platos_key_3min.mp4")
run(FF, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", "-movflags", "+faststart", final)
json.dump(dict(total_seconds=round(total, 1), voice=VOICE, rate_wpm=RATE, segments=log), open(os.path.join(V, "video_script.json"), "w"), indent=1)
shutil.rmtree(TMP)
print(f"wrote {final}: {total:.1f} s")
