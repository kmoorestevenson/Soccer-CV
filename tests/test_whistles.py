"""Whistle detection on made-up audio (no video or ffmpeg needed):  python -m pytest tests"""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stoppage_detection"))
from whistle_timestamps import CHUNK_S, detect_whistles, write_csv  # noqa: E402

SR = 16000


def noise(seconds, level=0.01):
    return np.random.default_rng(0).normal(0, level, int(seconds * SR)).astype(np.float32)


def add(audio, at, seconds, freqs, level):
    """Add steady (number) or gliding (function of time) tones to the audio."""
    t = np.arange(int(seconds * SR)) / SR
    for f in freqs:
        hz = f(t) if callable(f) else np.full(len(t), float(f))
        audio[int(at * SR): int(at * SR) + len(t)] += level * np.sin(2 * np.pi * np.cumsum(hz) / SR)
    return audio


@pytest.mark.parametrize("tones", [(3600, 4000), (3100, 3720), (3670, 4150)])      # last: Molten Valkeen / Dolfin F
def test_finds_a_two_tone_whistle(tones):
    found = detect_whistles(add(noise(10), 4.0, 0.5, tones, 0.01), SR)
    assert len(found) == 1
    assert found[0]["start"] == pytest.approx(4.0, abs=0.15)
    assert (found[0]["freq_hz"], found[0]["freq2_hz"]) == pytest.approx(tones, abs=20)


def test_finds_a_whistle_under_shouting():
    audio = add(noise(10), 3.8, 1.0, [220 * k for k in range(1, 9)], 0.05)      # much louder, but low
    assert len(detect_whistles(add(audio, 4.0, 0.5, (3600, 4000), 0.02), SR)) == 1


def test_a_voice_is_not_a_whistle():
    steady = [400 * k for k in range(1, 12)]
    gliding = [lambda t, k=k: k * (380 + 60 * np.sin(2 * np.pi * 2 * t)) for k in range(1, 12)]
    audio = add(add(noise(10), 2.0, 0.6, steady, 0.02), 6.0, 0.6, gliding, 0.02)
    assert detect_whistles(audio, SR) == []


def test_noise_silence_and_very_short_audio():
    assert detect_whistles(noise(10), SR) == []
    assert detect_whistles(np.zeros(5 * SR, np.float32), SR) == []
    assert detect_whistles(noise(0.05), SR) == []


def test_whistle_across_a_chunk_edge_is_reported_once():
    found = detect_whistles(add(noise(CHUNK_S + 20), CHUNK_S - 0.3, 0.8, (3600, 4000), 0.02), SR)
    assert len(found) == 1
    assert found[0]["duration"] == pytest.approx(0.8, abs=0.2)


def test_two_blasts_stay_two():
    audio = add(add(noise(10), 4.0, 0.4, (3600, 4000), 0.02), 5.0, 0.4, (3600, 4000), 0.02)
    assert len(detect_whistles(audio, SR)) == 2


def test_csv_with_and_without_categories(tmp_path):
    events = detect_whistles(add(noise(5), 2.0, 0.5, (3600, 4000), 0.02), SR)
    write_csv(tmp_path / "a.csv", events)
    write_csv(tmp_path / "b.csv", [dict(e, category="foul", confidence="low", evidence="-") for e in events])
    for name in ("a.csv", "b.csv"):
        header, row = csv.reader(open(tmp_path / name))
        assert len(header) == len(row)
