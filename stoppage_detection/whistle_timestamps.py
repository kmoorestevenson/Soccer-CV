"""
Timestamp referee whistles in a video.

Pulls the audio track with ffmpeg, looks for the two steady tones of a pealess referee whistle,
and reports when each whistle starts and ends.

Usage:
    python whistle_timestamps.py match.mp4
    python whistle_timestamps.py match.mp4 --csv whistles.csv --srt whistles.srt
    python whistle_timestamps.py match.mp4 --min-strength 9          # catch fainter whistles

Requires: ffmpeg on the PATH, and  pip install numpy scipy
"""
import argparse
import csv
import subprocess
import sys

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import find_peaks, stft

# What counts as a whistle; see detect_whistles().
FMIN, FMAX = 2850.0, 4400.0              # both tones lie in this band, Hz
MIN_GAP_HZ, MAX_GAP_HZ = 200.0, 800.0    # distance between the two tones
MIN_STRENGTH = 11.0                      # dB the weaker tone stands out from the frequencies around it
CLUTTER_DB = 1.5                         # ... and this much more for every other tone heard with them
MIN_DUR = 0.22                           # seconds the two tones hold
MAX_LADDER = 0.25                        # more than this below the tones = a voice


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
NFFT, HOP = 1024, 256            # 64 ms frames every 16 ms at 16 kHz
CHUNK_S, OVERLAP_S = 60.0, 5.0   # long matches are analysed a minute at a time


def _tone_strength(audio, sr):
    """How far each frequency stands out from its neighbours, averaged over ~0.16 s.

    Returns (freqs, times, strength in dB, level in dB). The averaging is what separates a whistle from a
    voice: a whistle's lines hold their pitch and add up, a voice's lines glide and smear out."""
    f, t, Z = stft(audio, fs=sr, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    keep = (f >= 1000) & (f <= 5000)
    f, level = f[keep], 20 * np.log10(np.abs(Z[keep]) + 1e-7)
    around = int(round(250 / (f[1] - f[0])))
    stand_out = level - median_filter(level, size=(2 * around + 1, 1), mode="nearest")
    stand_out -= np.maximum(np.median(stand_out, axis=1, keepdims=True), 0)      # constant hums don't count
    frames = max(int(round(0.16 * sr / HOP)), 1)
    strength = uniform_filter1d(np.clip(stand_out, -5, 25), frames, axis=1)
    busy = np.percentile(strength, 75, axis=1, keepdims=True)       # frequencies that flicker all the time
    strength -= np.maximum(busy - np.median(busy), 0)
    return f, t, strength, level


def _pair_tracks(f, strength, fmin, fmax, min_gap_hz, max_gap_hz, weakest=6.0, drift_hz=50.0, max_hole=6):
    """Follow every pair of tones that stays put. Each track is a list of (frame, strength of the
    weaker tone, low tone Hz, high tone Hz, voice-ladder ratio, number of other tones at that moment)."""
    df = f[1] - f[0]
    local_max = strength == maximum_filter1d(strength, 7, axis=0)
    peaks = local_max & (strength >= weakest) & ((f >= fmin) & (f <= fmax))[:, None]
    tracks, active = [], []
    for c in np.flatnonzero(peaks.sum(axis=0) >= 2):
        active = [tr for tr in active if c - tr[-1][0] <= max_hole]
        col, idx = strength[:, c], np.flatnonzero(peaks[:, c])
        pairs = [(min(col[i], col[j]), f[i], f[j]) for n, i in enumerate(idx) for j in idx[n + 1:]
                 if min_gap_hz <= f[j] - f[i] <= max_gap_hz]
        for q, lo, hi in sorted(pairs, reverse=True):
            # a voice is a ladder: the same spacing goes on below the two tones. A whistle has nothing there.
            rungs = [int(round((lo - k * (hi - lo) - f[0]) / df)) for k in (1, 2, 3)]
            rungs = [col[max(r - 1, 0): r + 2].max() for r in rungs if r >= 0]
            others = local_max[:, c] & (col > 0.5 * q) & (np.abs(f - lo) > 90) & (np.abs(f - hi) > 90)
            point = (c, q, lo, hi, np.mean(rungs) / q if rungs else 0.0, others.sum())
            for tr in active:
                last = tr[-1]
                if last[0] < c and abs(last[2] - lo) <= drift_hz and abs(last[3] - hi) <= drift_hz:
                    tr.append(point)
                    break
            else:
                active.append([point])
                tracks.append(active[-1])
    return tracks


def detect_whistles(audio, sr, fmin=FMIN, fmax=FMAX, min_gap_hz=MIN_GAP_HZ, max_gap_hz=MAX_GAP_HZ,
                    min_strength=MIN_STRENGTH, min_dur=MIN_DUR, max_ladder=MAX_LADDER, max_gap=0.15):
    """Return a list of dicts: start, end, duration, freq_hz, freq2_hz, tonal_db, loud_db, sweep_hz.

    Pealess referee whistles (Fox 40 type) sound two or three chambers at once, so they show up as
    two steady tones side by side, e.g. 3600 + 4000 Hz. An event is a whistle when
      1. two tones between fmin and fmax, min_gap_hz to max_gap_hz apart, both hold their pitch for min_dur,
      2. the weaker one stands out from the frequencies around it by min_strength dB (so the sound can be
         quiet, or partly covered by shouting, and still count),
         With shouting going on (many other tones at the same moment) it has to stand out more,
      3. the same spacing does not carry on below them, as it does for the harmonics of a voice
         (rungs below / pair <= max_ladder).
    Whistles less than max_gap apart are joined.
    """
    found = []
    step, size = int(CHUNK_S * sr), int((CHUNK_S + OVERLAP_S) * sr)
    for offset in range(0, max(len(audio), 1), step):
        chunk = audio[offset: offset + size]
        if len(chunk) < NFFT + 8 * HOP:
            continue
        f, t, strength, level = _tone_strength(chunk, sr)
        background = np.median(level, axis=1)
        for tr in _pair_tracks(f, strength, fmin, fmax, min_gap_hz, max_gap_hz):
            c, q, lo, hi, ladder, others = np.array(tr).T
            c = c.astype(int)
            if (c[-1] - c[0]) * HOP / sr < min_dur or len(c) * HOP / sr < min_dur:
                continue
            tonal = np.sort(q)[-10:].mean()
            needed = min_strength + CLUTTER_DB * max(others.mean() - 2, 0)      # 2: a whistle's own extra tones
            if tonal < needed or np.median(ladder) > max_ladder:
                continue
            row = np.searchsorted(f, lo)
            found.append({
                "start": offset / sr + float(t[c[0]]),
                "end": offset / sr + float(t[c[-1]]),
                "freq_hz": float(np.median(lo)),
                "freq2_hz": float(np.median(hi)),
                "tonal_db": float(tonal),
                "loud_db": float(np.percentile(level[row, c] - background[row], 90)),
                "sweep_hz": float(np.subtract(*np.percentile(lo, [90, 10]))),
            })

    events = []
    for e in sorted(found, key=lambda e: e["start"]):
        if events and e["start"] - events[-1]["end"] <= max_gap:
            last = events[-1]
            if last["tonal_db"] < 0.7 * e["tonal_db"]:
                events[-1] = e      # a much weaker lead-in is a shout, it doesn't set the start
            else:
                events[-1] = dict(max(last, e, key=lambda x: x["tonal_db"]),
                                  start=last["start"], end=max(last["end"], e["end"]))
        else:
            events.append(e)
    for e in events:
        e["duration"] = e["end"] - e["start"]
    return events


def detect_single_tone(audio, sr, fmin=2000.0, fmax=4500.0, nfft=1024, hop=256,
                       prom_db=20.0, loud_db=10.0, min_dur=0.25, max_gap=0.12,
                       min_purity=0.55, max_lines=3, low_margin_db=-6.0, max_sweep_hz=200.0):
    """The original detector, for whistles with a single tone (pea whistles). It misses most two-tone
    whistles and takes many shouts for whistles, so it only runs on request (--single-tone).

    Return a list of dicts: start, end, duration, freq_hz, tonal_db, loud_db, purity, sweep_hz.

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
                    "freq_hz", "freq2_hz", "tonal_db", "loud_db", "sweep_hz"]
                   + (["category", "confidence", "evidence", "referee_on_screen_pct", "manual_category"]
                      if stoppages else []))
        for n, e in enumerate(events, 1):
            row = [n, f"{e['start']:.3f}", f"{e['end']:.3f}", fmt(e["start"]),
                   fmt(e["end"]), f"{e['duration']:.3f}", f"{e['freq_hz']:.0f}",
                   f"{e['freq2_hz']:.0f}" if "freq2_hz" in e else "",
                   f"{e['tonal_db']:.1f}", f"{e['loud_db']:.1f}", f"{e['sweep_hz']:.0f}"]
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
    p.add_argument("--min-strength", type=float, default=MIN_STRENGTH,
                   help="dB the tones must stand out (lower = catches fainter whistles, more false alarms; default %(default)s)")
    p.add_argument("--min-dur", type=float, default=MIN_DUR, help="shortest whistle, seconds (default %(default)s)")
    p.add_argument("--max-ladder", type=float, default=MAX_LADDER,
                   help="voice test, 0-1 (lower = rejects more shouting; default %(default)s)")
    p.add_argument("--fmin", type=float, default=FMIN, help="lowest whistle tone, Hz (default %(default)s)")
    p.add_argument("--fmax", type=float, default=FMAX, help="highest whistle tone, Hz (default %(default)s)")
    p.add_argument("--single-tone", action="store_true",
                   help="use the original detector for one-tone (pea) whistles; many false alarms on shouting")
    p.add_argument("--sr", type=int, default=16000, help="analysis sample rate")
    a = p.parse_args()

    audio = extract_audio(a.video, a.sr)
    print(f"Audio: {len(audio) / a.sr:.1f} s at {a.sr} Hz")
    if a.single_tone:
        events = detect_single_tone(audio, a.sr)
    else:
        events = detect_whistles(audio, a.sr, a.fmin, a.fmax, min_strength=a.min_strength,
                                 min_dur=a.min_dur, max_ladder=a.max_ladder)

    if not events:
        print("No whistles found. Try a lower --min-strength, or --single-tone for a pea whistle.")
    for n, e in enumerate(events, 1):
        tones = f"{e['freq_hz']:.0f}" + (f" + {e['freq2_hz']:.0f}" if "freq2_hz" in e else "")
        print(f"#{n:<3} {fmt(e['start'])} -> {fmt(e['end'])}  "
              f"({e['duration']:.2f}s, {tones} Hz, stands out {e['tonal_db']:.0f} dB)")

    if a.csv:
        write_csv(a.csv, events)
        print(f"Saved {a.csv}")
    if a.srt:
        write_srt(a.srt, events)
        print(f"Saved {a.srt}")


if __name__ == "__main__":
    main()
