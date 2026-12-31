"""Test the model on a match from a shared Hudl or VEO link (or any video link or local file).

Downloads a stretch of the match, runs Active Play detection + tracking with one or more weights files, renders
the highlighted video for each, and writes a side-by-side summary so you can compare models on footage the model
has never seen.

    python tools/test_from_link.py "<hudl or veo link>" --start 25:40 --duration 60 \
        --weights weights.pt new_weights.pt

    # local file instead of a link
    python tools/test_from_link.py my_match.mp4 --start 10:00 --duration 30 --weights weights.pt

Output (default folder link_tests/<match-id>/):
    clip_<start>_<duration>s.mp4            the downloaded stretch (reused on the next run)
    <weights>.analysis.json.gz              detections + tracks
    <weights>.active.mp4                    rendered Active Play video
    summary.csv / printed table             per-model numbers:
        ball_det_%     frames where the ball tracker sits on a real detection this frame
        ball_track_%   frames with any ball position (real or coasting)
        players/frame  average tracked people with role "player"
        ref_frames_%   frames with at least one referee
        refs/frame     average referees per frame (more than ~1-3 usually means a team is being called referee)
        gk/frame       average goalkeepers per frame
        s/frame        detection speed on this machine

No account is needed: the link is the one you get to watch the game. See tools/fetch_clip.py for the link
types (Hudl schedule share links, Hudl watch/embed links, VEO match links via yt-dlp). ffmpeg must be on PATH.
Run from the repo root.
"""
import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soccer_active_play import pipeline  # noqa: E402
from tools.fetch_clip import fetch, seconds  # noqa: E402
from soccer_active_play.active_play import ActivePlayConfig  # noqa: E402
from soccer_active_play.detectors import GOALKEEPER, PLAYER, REFEREE, make_detector  # noqa: E402


def match_id(src):
    m = re.search(r"/matches/([^/?#]+)", src) or re.search(r"[?&]s=([^&#]+)", src) or re.search(r"[?&]b=(\d+)", src) \
        or re.search(r"/broadcast/(?:embed/)?(\d+)", src)
    if m:
        return m.group(1)
    return re.sub(r"[^A-Za-z0-9_-]+", "_", Path(src).stem if os.path.exists(src) else src)[-60:]


def summarize(frames, seconds_taken):
    n = max(1, len(frames))
    ball_det = sum(1 for f in frames if f["ball"] is not None and f["ball"][2] == 0)
    ball_any = sum(1 for f in frames if f["ball"] is not None)
    roles = [[p[5] for p in f["players"]] for f in frames]
    players = sum(r.count(PLAYER) for r in roles)
    refs = sum(r.count(REFEREE) for r in roles)
    gks = sum(r.count(GOALKEEPER) for r in roles)
    return {
        "frames": len(frames),
        "ball_det_%": round(100 * ball_det / n, 1),
        "ball_track_%": round(100 * ball_any / n, 1),
        "players/frame": round(players / n, 1),
        "ref_frames_%": round(100 * sum(1 for r in roles if REFEREE in r) / n, 1),
        "refs/frame": round(refs / n, 2),
        "gk/frame": round(gks / n, 2),
        "s/frame": round(seconds_taken / n, 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="shared Hudl or VEO link, another video link, or a local file")
    ap.add_argument("--weights", nargs="+", required=True, help="one or more weights files to compare")
    ap.add_argument("--start", default="0", help="where to start, e.g. 25:40 (default 0)")
    ap.add_argument("--duration", type=float, default=60, help="seconds to test (default 60)")
    ap.add_argument("--out", type=Path, help="output folder (default link_tests/<match-id>)")
    ap.add_argument("--format", help="yt-dlp format override (see: yt-dlp -F <link>)")
    ap.add_argument("--ball-weights", help="ball-only model: also test each --weights with its ball taken from this "
                                           "model (squashed to a square, as it was trained)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", help="e.g. 0, cuda:0, mps, cpu")
    ap.add_argument("--hfov", type=float, default=70.0)
    ap.add_argument("--radius", type=float, default=5.0, help="Active Play radius in yards for the rendered video")
    ap.add_argument("--no-render", action="store_true", help="numbers only, skip the highlighted videos")
    a = ap.parse_args()

    start = seconds(a.start)
    out = a.out or Path("link_tests") / match_id(a.source)
    out.mkdir(parents=True, exist_ok=True)
    clip = out / f"clip_{int(start)}s_{int(a.duration)}s.mp4"
    title = ""
    if clip.exists():
        print(f"reusing {clip}")
    else:
        print(f"fetching {a.duration:g} s from {a.start} ...")
        title = fetch(a.source, start, a.duration, clip, a.format)
    if not clip.exists():
        raise SystemExit("download finished but no clip was written")

    rows = []
    runs = [(w, None) for w in a.weights] + [(w, a.ball_weights) for w in a.weights if a.ball_weights]
    for w, bw in runs:
        name = Path(w).stem + (f"+{Path(bw).stem}" if bw else "")
        det = make_detector(w, imgsz=a.imgsz, conf={"player": 0.35, "goalkeeper": 0.35, "referee": 0.35,
                                                    "ball": 0.10}, device=a.device, ball_weights=bw)
        ana = out / f"{name}.analysis.json.gz"
        t0 = time.time()
        _, frames = pipeline.analyze(str(clip), det, str(ana), a.hfov)
        row = {"run": name, "weights": w + (f" + ball {bw}" if bw else ""), **summarize(frames, time.time() - t0)}
        if not a.no_render:
            vid = out / f"{name}.active.mp4"
            pipeline.render(str(clip), str(ana), str(vid), ActivePlayConfig(a.radius), timeline=True)
            row["video"] = str(vid)
        rows.append(row)

    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    cols = [c for c in rows[0] if c not in ("run", "weights", "video")]
    print(f"\n{title or a.source}  [{a.start} + {a.duration:g} s]")
    print(f"{'run':<28}" + "".join(f"{c:>15}" for c in cols))
    for r in rows:
        print(f"{r['run']:<28}" + "".join(f"{r[c]:>15}" for c in cols))
    print(f"\nsummary -> {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
