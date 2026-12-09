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
from scipy.signal import find_peaks, stft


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
                    prom_db=20.0, loud_db=10.0, min_dur=0.25, max_gap=0.12,
                    min_purity=0.55, max_lines=3, low_margin_db=-6.0, max_sweep_hz=200.0):
    """Return a list of dicts: start, end, duration, freq_hz, tonal_db, loud_db, purity.

    A frame counts as 'whistle' when, inside [fmin, fmax]:
      1. tonal:   the strongest bin stands out from the rest of the band by >= prom_db
                  (crowd noise is broadband, so it rarely does),
      2. loud:    that peak is >= loud_db above the clip's typical background level,
      3. pure:    at least min_purity of the band's energy sits within +-120 Hz of the
                  peak, and at most max_lines spectral lines are within 10 dB of it.
                  Speech fails this: a voice is a ladder of harmonics, not one line.
      4. not low: the peak is no more than |low_margin_db| below the strongest
                  150-1200 Hz bin. Speech is dominated by low-frequency energy.
    Consecutive whistle frames are merged (gaps up to max_gap are bridged, which
    covers the trill of a pea whistle). Events are then dropped if they are shorter than
    min_dur or if the tone wanders more than max_sweep_hz (a voice glides, a whistle
    holds its pitch).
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

    # cheap tests on every frame first ...
    cand = (tonal >= prom_db) & (loud >= loud_db)
    low = (f >= 150) & (f <= 1200)
    low_peak = mag[low].max(axis=0)
    rel_low = 20 * np.log10((pk + eps) / (low_peak + eps))   # whistle peak vs loudest low bin
    cand &= rel_low >= low_margin_db

    # ... then the speech test (one dominant line vs a harmonic ladder), candidates only
    bw = max(int(round(120.0 / (f[1] - f[0]))), 1)
    power = B ** 2
    purity = np.zeros(len(cols))
    lines = np.zeros(len(cols), dtype=int)
    for c in np.flatnonzero(cand):
        col, i = power[:, c], pk_idx[c]
        purity[c] = col[max(i - bw, 0): i + bw + 1].sum() / (col.sum() + 1e-20)
        lines[c] = len(find_peaks(col, height=col[i] * 0.1, distance=bw)[0])
    is_w = cand & (purity >= min_purity) & (lines <= max_lines)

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
        # how far the tone wanders (10th-90th percentile of its frequency track)
        sweep = float(np.subtract(*np.percentile(freq[seg][voiced], [90, 10])))
        if sweep > max_sweep_hz:
            continue
        out.append({
            "start": t0,
            "end": t1,
            "duration": t1 - t0,
            "freq_hz": float(np.median(freq[seg][voiced])),
            "tonal_db": float(np.mean(tonal[seg][voiced])),
            "loud_db": float(np.mean(loud[seg][voiced])),
            "purity": float(np.mean(purity[seg][voiced])),
            "sweep_hz": sweep,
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
    """One row per whistle. When the events were categorized as stoppages (minimal_metrics.py),
    the category, confidence, evidence and referee-on-screen share are added, plus an empty
    manual_category column to fill in corrections."""
    stoppages = bool(events) and "category" in events[0]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "start_s", "end_s", "start_hms", "end_hms", "duration_s",
                    "freq_hz", "tonal_db", "loud_db", "purity", "sweep_hz"]
                   + (["category", "confidence", "evidence", "referee_on_screen_pct", "manual_category"]
                      if stoppages else []))
        for n, e in enumerate(events, 1):
            row = [n, f"{e['start']:.3f}", f"{e['end']:.3f}", fmt(e["start"]),
                   fmt(e["end"]), f"{e['duration']:.3f}", f"{e['freq_hz']:.0f}",
                   f"{e['tonal_db']:.1f}", f"{e['loud_db']:.1f}", f"{e['purity']:.2f}", f"{e['sweep_hz']:.0f}"]
            if stoppages:
                row += [e["category"], e["confidence"], e["evidence"], e.get("referee_on_screen_pct", ""), ""]
            w.writerow(row)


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
    p.add_argument("--prom-db", type=float, default=20.0,
                   help="how far the tone must stand above the band (lower = more sensitive)")
    p.add_argument("--min-purity", type=float, default=0.55,
                   help="share of band energy that must sit at the tone, 0-1 "
                        "(raise to reject more speech, lower to catch weaker whistles)")
    p.add_argument("--max-lines", type=int, default=3,
                   help="max spectral lines within 10 dB of the peak (speech has many)")
    p.add_argument("--low-margin-db", type=float, default=-6.0,
                   help="tone may be at most this many dB below the loudest 150-1200 Hz "
                        "bin (speech is low-frequency heavy; lower = more permissive)")
    p.add_argument("--loud-db", type=float, default=10.0,
                   help="how far above background it must be (lower = more sensitive)")
    p.add_argument("--min-dur", type=float, default=0.25, help="shortest whistle, seconds")
    p.add_argument("--max-sweep-hz", type=float, default=200.0,
                   help="reject tones whose pitch wanders more than this (voices glide)")
    p.add_argument("--max-gap", type=float, default=0.12,
                   help="bridge silences up to this long inside one whistle, seconds")
    p.add_argument("--sr", type=int, default=16000, help="analysis sample rate")
    a = p.parse_args()

    audio = extract_audio(a.video, a.sr)
    print(f"Audio: {len(audio) / a.sr:.1f} s at {a.sr} Hz")
    events = detect_whistles(audio, a.sr, a.fmin, a.fmax, prom_db=a.prom_db,
                             loud_db=a.loud_db, min_dur=a.min_dur, max_gap=a.max_gap,
                             min_purity=a.min_purity, max_lines=a.max_lines,
                             low_margin_db=a.low_margin_db,
                             max_sweep_hz=a.max_sweep_hz)

    if not events:
        print("No whistles found. Try lowering --prom-db / --loud-db or widening --fmin/--fmax.")
    for n, e in enumerate(events, 1):
        print(f"#{n:<3} {fmt(e['start'])} -> {fmt(e['end'])}  "
              f"({e['duration']:.2f}s, ~{e['freq_hz']:.0f} Hz, "
              f"tonal {e['tonal_db']:.0f} dB, purity {e['purity']:.2f}, sweep {e['sweep_hz']:.0f} Hz, "
              f"+{e['loud_db']:.0f} dB over background)")

    if a.csv:
        write_csv(a.csv, events)
        print(f"Saved {a.csv}")
    if a.srt:
        write_srt(a.srt, events)
        print(f"Saved {a.srt}")


if __name__ == "__main__":
    main()
