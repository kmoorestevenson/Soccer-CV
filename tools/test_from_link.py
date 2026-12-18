"""Test the model on a match from a VEO link (or any video link or local file).

Downloads a stretch of the match, runs Active Play detection + tracking with one or more weights files, renders
the highlighted video for each, and writes a side-by-side summary so you can compare models on footage the model
has never seen.

    python tools/test_from_link.py https://app.veo.co/matches/<match-id>/ --start 25:40 --duration 60 \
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

Only public (shared) VEO match links download without signing in. A private match needs --cookies-from-browser
chrome (or firefox, safari, edge) while you are signed in to VEO in that browser.

The links are fetched with yt-dlp (pip install -U yt-dlp), which knows VEO's match pages; ffmpeg must be on PATH to
cut the stretch. Run from the repo root.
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
from soccer_active_play.active_play import ActivePlayConfig  # noqa: E402
from soccer_active_play.detectors import GOALKEEPER, PLAYER, REFEREE, make_detector  # noqa: E402


def seconds(s):
    """'25:40', '1:02:03' or '95.5' -> seconds."""
    parts = [float(p) for p in str(s).split(":")]
    total = 0.0
    for p in parts:
        total = total * 60 + p
    return total


def match_id(src):
    m = re.search(r"/matches/([^/?#]+)", src)
    if m:
        return m.group(1)
    return re.sub(r"[^A-Za-z0-9_-]+", "_", Path(src).stem if os.path.exists(src) else src)[-60:]


def is_url(src):
    return re.match(r"https?://", src) is not None


def download(url, start, duration, out_path, cookies_from_browser=None, fmt=None):
    try:
        import yt_dlp
        from yt_dlp.utils import download_range_func
    except ImportError:
        raise SystemExit("links need yt-dlp: pip install -U yt-dlp")
    opts = {
        "outtmpl": str(out_path.with_suffix("")) + ".%(ext)s",
        # VEO lists the follow-cam ("standard") render and sometimes a panorama; the follow-cam is what the
        # model was trained on, so skip panorama unless nothing else exists
        "format": fmt or "best[format_id!*=panorama][ext=mp4]/best[format_id!*=panorama]/best",
        "download_ranges": download_range_func(None, [(start, start + duration)]),
        "force_keyframes_at_cuts": True,
        "merge_output_format": "mp4",
        "quiet": False,
        "noprogress": False,
    }
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        got = Path(ydl.prepare_filename(info))
    if got.suffix != ".mp4" and got.with_suffix(".mp4").exists():
        got = got.with_suffix(".mp4")
    if got != out_path:
        got.replace(out_path)
    return info.get("title") or ""


def cut_local(src, start, duration, out_path):
    import subprocess
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", src, "-t", str(duration),
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-an", str(out_path)]
    if subprocess.run(cmd).returncode != 0:
        raise SystemExit("ffmpeg could not cut the clip (is ffmpeg on PATH?)")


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
    ap.add_argument("source", help="VEO match link (https://app.veo.co/matches/...), another video link, or a file")
    ap.add_argument("--weights", nargs="+", required=True, help="one or more weights files to compare")
    ap.add_argument("--start", default="0", help="where to start, e.g. 25:40 (default 0)")
    ap.add_argument("--duration", type=float, default=60, help="seconds to test (default 60)")
    ap.add_argument("--out", type=Path, help="output folder (default link_tests/<match-id>)")
    ap.add_argument("--cookies-from-browser", help="chrome|firefox|safari|edge: for private VEO matches")
    ap.add_argument("--format", help="yt-dlp format override (see: yt-dlp -F <link>)")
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
    elif is_url(a.source):
        print(f"downloading {a.duration:g} s from {start:g} s ...")
        title = download(a.source, start, a.duration, clip, a.cookies_from_browser, a.format)
    else:
        if not os.path.exists(a.source):
            raise SystemExit(f"not a link and no such file: {a.source}")
        cut_local(a.source, start, a.duration, clip)
    if not clip.exists():
        raise SystemExit("download finished but no clip was written")

    rows = []
    for w in a.weights:
        name = Path(w).stem
        det = make_detector(w, imgsz=a.imgsz, conf={"player": 0.35, "goalkeeper": 0.35, "referee": 0.35,
                                                    "ball": 0.10}, device=a.device)
        ana = out / f"{name}.analysis.json.gz"
        t0 = time.time()
        _, frames = pipeline.analyze(str(clip), det, str(ana), a.hfov)
        row = {"weights": w, **summarize(frames, time.time() - t0)}
        if not a.no_render:
            vid = out / f"{name}.active.mp4"
            pipeline.render(str(clip), str(ana), str(vid), ActivePlayConfig(a.radius), timeline=True)
            row["video"] = str(vid)
        rows.append(row)

    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    cols = [c for c in rows[0] if c not in ("weights", "video")]
    print(f"\n{title or a.source}  [{a.start} + {a.duration:g} s]")
    print(f"{'weights':<28}" + "".join(f"{c:>15}" for c in cols))
    for r in rows:
        print(f"{Path(r['weights']).name:<28}" + "".join(f"{r[c]:>15}" for c in cols))
    print(f"\nsummary -> {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
