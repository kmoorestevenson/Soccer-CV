"""
Timestamp referee whistles in a video.

Pulls the audio track with ffmpeg, looks for loud, narrow-band (tonal) energy in the
whistle frequency range, and reports when each whistle starts and ends.

Usage:
    python whistle_timestamps.py match.mp4
    python whistle_timestamps.py match.mp4 --csv whistles.csv --srt whistles.srt
    python whistle_timestamps.py match.mp4 --fmin 2200 --fmax 4200 --prom-db 14

Requires: ffmpeg on the PATH, and  pip install numpy scipy
"""
import argparse
import csv
import subprocess
import sys

import numpy as np
from scipy.signal import stft


# ------------------------------------------------------------------ audio loading
def extract_audio(video, sr):
    """Decode the first audio track to mono float32 at `sr` Hz using ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-i", video, "-map", "0:a:0", "-vn",
           "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True)
    except FileNotFoundError:
        sys.exit("ffmpeg was not found. Install it and make sure it is on your PATH.")
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if proc.returncode != 0 or audio.size == 0:
        msg = proc.stderr.decode(errors="ignore").strip()
        sys.exit(f"Could not read an audio track from '{video}'.\n{msg}")
    return audio


# --------------------------------------------------------------------- detection
def detect_whistles(audio, sr, fmin=2000.0, fmax=4500.0, nfft=1024, hop=256,
                    prom_db=15.0, loud_db=10.0, min_dur=0.15, max_gap=0.12):
    """Return a list of dicts: start, end, duration, freq_hz, tonal_db, loud_db.

    A frame counts as 'whistle' when, inside [fmin, fmax]:
      1. tonal:  the strongest bin stands out from the rest of the band by >= prom_db
                 (crowd noise is broadband, so it rarely does), and
      2. loud:   that peak is >= loud_db above the clip's typical background level.
    Consecutive whistle frames are merged (gaps up to max_gap are bridged, which
    covers the trill of a pea whistle) and events shorter than min_dur are dropped.
    """
    f, t, Z = stft(audio, fs=sr, nperseg=nfft, noverlap=nfft - hop,
                   boundary=None, padded=False)
    mag = np.abs(Z)
    band = (f >= fmin) & (f <= fmax)
    B, fb = mag[band], f[band]
    if B.shape[0] < 4 or B.shape[1] == 0:
        return []

    cols = np.arange(B.shape[1])
    pk_idx = B.argmax(axis=0)
    pk = B[pk_idx, cols]
    eps = 1e-10
    tonal = 20 * np.log10((pk + eps) / (np.median(B, axis=0) + eps))     # peak vs band median
    pk_db = 20 * np.log10(pk + eps)
    floor = np.percentile(pk_db, 30)                                     # typical background
    loud = pk_db - floor

    # parabolic interpolation for a sharper frequency estimate
    freq = fb[pk_idx].copy()
    inner = (pk_idx > 0) & (pk_idx < len(fb) - 1)
    a = B[pk_idx[inner] - 1, cols[inner]]
    b = pk[inner]
    c = B[pk_idx[inner] + 1, cols[inner]]
    denom = a - 2 * b + c
    shift = np.where(np.abs(denom) > eps, 0.5 * (a - c) / denom, 0.0)
    freq[inner] = fb[pk_idx[inner]] + np.clip(shift, -1, 1) * (fb[1] - fb[0])

    is_w = (tonal >= prom_db) & (loud >= loud_db)

    # bridge short gaps, then collect runs of True
    gap_frames = int(round(max_gap * sr / hop))
    idx = np.flatnonzero(is_w)
    events = []
    if idx.size:
        start = prev = idx[0]
        for i in idx[1:]:
            if i - prev - 1 > gap_frames:
                events.append((start, prev))
                start = i
            prev = i
        events.append((start, prev))

    frame_len = nfft / sr
    out = []
    for s, e in events:
        t0 = float(t[s] - frame_len / 2)
        t1 = float(t[e] + frame_len / 2)
        t0 = max(t0, 0.0)
        if t1 - t0 < min_dur:
            continue
        seg = slice(s, e + 1)
        voiced = is_w[seg]
        out.append({
            "start": t0,
            "end": t1,
            "duration": t1 - t0,
            "freq_hz": float(np.median(freq[seg][voiced])),
            "tonal_db": float(np.mean(tonal[seg][voiced])),
            "loud_db": float(np.mean(loud[seg][voiced])),
        })
    return out


# ------------------------------------------------------------------------ output
def fmt(seconds, srt=False):
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{',' if srt else '.'}{ms:03d}"


def write_csv(path, events):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "start_s", "end_s", "start_hms", "end_hms", "duration_s",
                    "freq_hz", "tonal_db", "loud_db"])
        for n, e in enumerate(events, 1):
            w.writerow([n, f"{e['start']:.3f}", f"{e['end']:.3f}", fmt(e["start"]),
                        fmt(e["end"]), f"{e['duration']:.3f}", f"{e['freq_hz']:.0f}",
                        f"{e['tonal_db']:.1f}", f"{e['loud_db']:.1f}"])


def write_srt(path, events, min_show=1.0):
    """Subtitle track: load it next to the video in VLC/mpv to see a 'Whistle' caption."""
    with open(path, "w", encoding="utf-8") as fh:
        for n, e in enumerate(events, 1):
            end = max(e["end"], e["start"] + min_show)
            fh.write(f"{n}\n{fmt(e['start'], True)} --> {fmt(end, True)}\nWHISTLE {n}\n\n")


def main():
    p = argparse.ArgumentParser(description="Timestamp referee whistles in a video.")
    p.add_argument("video")
    p.add_argument("--csv", help="write results to this CSV file")
    p.add_argument("--srt", help="write a subtitle file with a caption at each whistle")
    p.add_argument("--fmin", type=float, default=2000.0, help="whistle band low edge, Hz")
    p.add_argument("--fmax", type=float, default=4500.0, help="whistle band high edge, Hz")
    p.add_argument("--prom-db", type=float, default=15.0,
                   help="how far the tone must stand above the band (lower = more sensitive)")
    p.add_argument("--loud-db", type=float, default=10.0,
                   help="how far above background it must be (lower = more sensitive)")
    p.add_argument("--min-dur", type=float, default=0.15, help="shortest whistle, seconds")
    p.add_argument("--max-gap", type=float, default=0.12,
                   help="bridge silences up to this long inside one whistle, seconds")
    p.add_argument("--sr", type=int, default=16000, help="analysis sample rate")
    a = p.parse_args()

    audio = extract_audio(a.video, a.sr)
    print(f"Audio: {len(audio) / a.sr:.1f} s at {a.sr} Hz")
    events = detect_whistles(audio, a.sr, a.fmin, a.fmax, prom_db=a.prom_db,
                             loud_db=a.loud_db, min_dur=a.min_dur, max_gap=a.max_gap)

    if not events:
        print("No whistles found. Try lowering --prom-db / --loud-db or widening --fmin/--fmax.")
    for n, e in enumerate(events, 1):
        print(f"#{n:<3} {fmt(e['start'])} -> {fmt(e['end'])}  "
              f"({e['duration']:.2f}s, ~{e['freq_hz']:.0f} Hz, "
              f"tonal {e['tonal_db']:.0f} dB, +{e['loud_db']:.0f} dB over background)")

    if a.csv:
        write_csv(a.csv, events)
        print(f"Saved {a.csv}")
    if a.srt:
        write_srt(a.srt, events)
        print(f"Saved {a.srt}")


if __name__ == "__main__":
    main()
