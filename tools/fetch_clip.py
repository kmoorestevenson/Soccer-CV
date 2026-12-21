"""Download a stretch of a match from a shared Hudl or VEO link, no account needed.

    python tools/fetch_clip.py "<hudl or veo link>" --start 25:40 --duration 60 -o clip.mp4

Supported links
  Hudl  fan.hudl.com/...schedule?...&s=<id>...    the "share" link of a game on an organization's schedule
        vcloud.hudl.com/broadcast/embed/<broadcast id>
        any .m3u8 stream link
        Only free broadcasts work (no login, no pay-per-view).
  VEO   app.veo.co/matches/<match id>/            a shared match link (via yt-dlp: pip install -U yt-dlp)
  Other anything yt-dlp can download

Hudl games are HLS streams cut into ~4 s pieces, so only the pieces covering --start..--start+--duration are
downloaded (a 60 s stretch is ~20 MB instead of the whole 2-3 GB game). ffmpeg (on PATH) trims to the exact second.
"""
import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
HUDL_GRAPHQL = "https://www.hudl.com/api/public/graphql/query"
BROADCAST_QUERY = """query Web_Fan_GetBroadcastByScheduleEntryId_r1($scheduleEntryId: ID!) {
  getBroadcastByScheduleEntryId(scheduleEntryId: $scheduleEntryId) {
    broadcastId internalId title status requireLogin available embedCodeSrc broadcastDateUtc __typename
  }
}"""


def seconds(s):
    """'25:40', '1:02:03' or '95.5' -> seconds."""
    total = 0.0
    for p in str(s).split(":"):
        total = total * 60 + float(p)
    return total


def http(url, data=None, headers=None):
    h = {"User-Agent": UA, "Accept-Encoding": "gzip"}
    h.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=h)
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read()
    # Hudl's playlist server gzips whatever the request says
    return gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body


# ------------------------------------------------------------------ Hudl
def is_hudl(url):
    return re.search(r"(^|\.)hudl\.com/", url) is not None or ".m3u8" in url


def hudl_broadcast_id(url):
    """Shared schedule link (s=<schedule entry id>), watch link (b=<id>) or vcloud embed link -> broadcast id, title."""
    m = re.search(r"vcloud\.hudl\.com/broadcast/(?:embed/)?(\d+)", url)
    if m:
        return m.group(1), ""
    q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    if "b" in q and q["b"][0].isdigit():
        return q["b"][0], ""
    if "s" not in q:
        raise SystemExit("this Hudl link has no game in it (expected '...&s=<id>' from the game's Share button)")
    entry = q["s"][0]
    body = json.dumps({"operationName": "Web_Fan_GetBroadcastByScheduleEntryId_r1",
                       "variables": {"scheduleEntryId": entry}, "query": BROADCAST_QUERY}).encode()
    res = json.loads(http(HUDL_GRAPHQL, body, {"Content-Type": "application/json", "Origin": "https://fan.hudl.com"}))
    b = (res.get("data") or {}).get("getBroadcastByScheduleEntryId")
    if not b:
        raise SystemExit("Hudl has no video for this game (no broadcast on the schedule entry)")
    if b.get("requireLogin") not in (None, "no") or not b.get("available", True):
        raise SystemExit(f"this Hudl broadcast needs a login or purchase (status {b.get('status')})")
    return str(b.get("internalId") or b.get("broadcastId")), b.get("title") or ""


def hudl_master_playlist(broadcast_id):
    vmap = http(f"https://vcloud.hudl.com/api/broadcast/vmap/{broadcast_id}?minify_js=1").decode("utf-8", "replace")
    m = re.search(r"<Content[^>]*>\s*<!\[CDATA\[(.*?)\]\]>", vmap, re.S)
    if not m or ".m3u8" not in m.group(1):
        status = re.search(r'Broadcast [^>]*status="([^"]+)"', vmap)
        raise SystemExit(f"no video stream for broadcast {broadcast_id} (status {status.group(1) if status else '?'})")
    t = re.search(r'Broadcast [^>]*title="([^"]+)"', vmap)
    return m.group(1).strip(), (t.group(1) if t else "")


def pick_variant(master_url):
    """Highest-resolution H.264 variant (OpenCV can't always read HEVC)."""
    text = http(master_url).decode()
    if "#EXT-X-STREAM-INF" not in text:
        return master_url, text
    best = None
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("#EXT-X-STREAM-INF"):
            bw = int(re.search(r"BANDWIDTH=(\d+)", line).group(1))
            codecs = re.search(r'CODECS="([^"]*)"', line)
            h264 = codecs is None or "avc1" in codecs.group(1)
            uri = next(l for l in lines[i + 1:] if l and not l.startswith("#"))
            key = (h264, bw)
            if best is None or key > best[0]:
                best = (key, urllib.parse.urljoin(master_url, uri))
    url = best[1]
    return url, http(url).decode()


def download_hls_range(media_url, media_text, start, duration, out_path, workdir):
    """Fetch only the segments that cover [start, start+duration]; returns the time offset of the first one."""
    init_uri, segs, t = None, [], 0.0
    dur = None
    for line in media_text.splitlines():
        if line.startswith("#EXT-X-MAP"):
            init_uri = re.search(r'URI="([^"]+)"', line).group(1)
        elif line.startswith("#EXT-X-KEY") and "METHOD=NONE" not in line:
            raise SystemExit("this stream is encrypted; can't download it")
        elif line.startswith("#EXTINF"):
            dur = float(line.split(":", 1)[1].split(",")[0])
        elif line and not line.startswith("#") and dur is not None:
            segs.append((t, dur, urllib.parse.urljoin(media_url, line)))
            t += dur
            dur = None
    if not segs:
        raise SystemExit("empty video playlist")
    end = start + duration
    if start >= t:
        raise SystemExit(f"--start is past the end of the video ({t / 60:.1f} min long)")
    chosen = [s for s in segs if s[0] + s[1] > start and s[0] < end]
    first = chosen[0][0]
    ext = ".mp4" if init_uri else ".ts"
    joined = Path(workdir) / f"joined{ext}"
    with open(joined, "wb") as fh:
        if init_uri:
            fh.write(http(urllib.parse.urljoin(media_url, init_uri)))
        for k, (_, _, u) in enumerate(chosen, 1):
            fh.write(http(u))
            sys.stderr.write(f"\r  segment {k}/{len(chosen)}")
    sys.stderr.write("\n")
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start - first:.3f}", "-i", str(joined), "-t", f"{duration:.3f}",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac", str(out_path)]
    if subprocess.run(cmd).returncode != 0:
        raise SystemExit("ffmpeg could not trim the downloaded video (is ffmpeg on PATH?)")
    return t


def fetch_hudl(url, start, duration, out_path):
    if ".m3u8" in url:
        master, title = url, ""
    else:
        bid, title = hudl_broadcast_id(url)
        master, vtitle = hudl_master_playlist(bid)
        title = title or vtitle
    media_url, media_text = pick_variant(master)
    with tempfile.TemporaryDirectory() as tmp:
        total = download_hls_range(media_url, media_text, start, duration, out_path, tmp)
    print(f"{title or 'Hudl video'} ({total / 60:.0f} min) -> {out_path}")
    return title


# ------------------------------------------------------------------ VEO / anything else
def fetch_ytdlp(url, start, duration, out_path, fmt=None):
    try:
        import yt_dlp
        from yt_dlp.utils import download_range_func
    except ImportError:
        raise SystemExit("this link needs yt-dlp: pip install -U yt-dlp")
    out_path = Path(out_path)
    opts = {
        "outtmpl": str(out_path.with_suffix("")) + ".%(ext)s",
        # VEO lists the follow-cam ("standard") render and sometimes a panorama; the model is trained on follow-cam
        "format": fmt or "best[format_id!*=panorama][ext=mp4]/best[format_id!*=panorama]/best",
        "download_ranges": download_range_func(None, [(start, start + duration)]),
        "force_keyframes_at_cuts": True,
        "merge_output_format": "mp4",
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        got = Path(ydl.prepare_filename(info))
    if not got.exists() and got.with_suffix(".mp4").exists():
        got = got.with_suffix(".mp4")
    if got != out_path:
        shutil.move(str(got), out_path)
    return info.get("title") or ""


def cut_local(src, start, duration, out_path):
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", src, "-t", str(duration),
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-an", str(out_path)]
    if subprocess.run(cmd).returncode != 0:
        raise SystemExit("ffmpeg could not cut the clip (is ffmpeg on PATH?)")
    return Path(src).stem


def fetch(source, start, duration, out_path, fmt=None):
    """Write [start, start+duration] s of a link or local file to out_path; returns the video's title."""
    if os.path.exists(source):
        return cut_local(source, start, duration, out_path)
    if not re.match(r"https?://", source):
        raise SystemExit(f"not a link and no such file: {source}")
    if is_hudl(source):
        return fetch_hudl(source, start, duration, out_path)
    return fetch_ytdlp(source, start, duration, out_path, fmt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="Hudl or VEO link, other video link, or a local file")
    ap.add_argument("--start", default="0", help="e.g. 25:40 (default 0)")
    ap.add_argument("--duration", type=float, default=60, help="seconds (default 60)")
    ap.add_argument("-o", "--out", default="clip.mp4")
    a = ap.parse_args()
    fetch(a.source, seconds(a.start), a.duration, a.out)


if __name__ == "__main__":
    main()
