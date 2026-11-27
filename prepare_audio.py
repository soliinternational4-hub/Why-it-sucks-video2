"""Normalize the four voiceover parts, concatenate them with 0.5s pauses,
and synthesize a dark ambient hum bed.

Outputs:
  normalized/partN.wav   EBU R128 normalized parts (44.1 kHz stereo)
  full_voiceover.mp3     the concatenated voiceover
  ambient_hum.wav        the synth hum bed (same length as the voiceover)
  final_mix.wav          voice + hum at 10% level (used for the video mux)
  segments.json          exact per-part timings used by the animation
"""

import json
import re
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SR = 44100
CH = 2
PAUSE = 0.5
TARGET_I = -16.0
TARGET_TP = -1.5
TARGET_LRA = 11.0

PARTS = [
    "why it sucksNvidia CEO 1.mp3",
    "why it sucks navidia CEO 2.mp3",
    "why it sucks Nvidia CEO 3.mp3",
    "why it sucks Nvidia CEO 4.mp3",
]


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


FFMPEG = ffmpeg_exe()


def run(args: list[str]) -> str:
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(args)}\n{proc.stderr[-3000:]}")
    return proc.stderr


def measure_loudness(src: Path) -> dict:
    out = run(
        [
            FFMPEG, "-hide_banner", "-nostats", "-i", str(src),
            "-af", f"loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA={TARGET_LRA}:print_format=json",
            "-f", "null", "-",
        ]
    )
    block = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", out, re.S)
    if not block:
        raise RuntimeError(f"could not parse loudnorm output for {src}")
    return json.loads(block[-1])


def normalize(src: Path, dst: Path) -> None:
    m = measure_loudness(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            FFMPEG, "-hide_banner", "-nostats", "-y", "-i", str(src),
            "-af",
            (
                f"loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA={TARGET_LRA}"
                f":measured_I={m['input_i']}:measured_TP={m['input_tp']}"
                f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}"
                f":offset={m['target_offset']}:linear=true"
            ),
            "-ar", str(SR), "-ac", str(CH), "-c:a", "pcm_s16le", str(dst),
        ]
    )


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == CH
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return data.reshape(-1, CH).astype(np.float64) / 32768.0


def write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(CH)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def one_pole_lowpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    a = np.exp(-2.0 * np.pi * cutoff / SR)
    y = np.empty_like(x)
    acc = 0.0
    for i in range(x.shape[0]):
        acc = (1.0 - a) * x[i] + a * acc
        y[i] = acc
    return y


def make_hum(seconds: float) -> np.ndarray:
    n = int(round(seconds * SR))
    t = np.arange(n) / SR

    def drone(freq: float, detune: float, lfo_hz: float, phase: float) -> np.ndarray:
        det = freq * (1.0 + detune)
        mod = 0.72 + 0.28 * np.sin(2 * np.pi * lfo_hz * t + phase)
        return mod * (np.sin(2 * np.pi * freq * t) + 0.55 * np.sin(2 * np.pi * det * t + 1.7))

    sig = (
        0.50 * drone(55.0, 0.0016, 0.031, 0.0)      # A1
        + 0.34 * drone(82.41, -0.0019, 0.043, 1.3)   # E2
        + 0.22 * drone(110.0, 0.0011, 0.027, 2.6)    # A2
        + 0.16 * drone(27.5, 0.0024, 0.019, 4.0)     # sub
    )

    rng = np.random.default_rng(7)
    noise = one_pole_lowpass(rng.standard_normal(n), 320.0)
    noise /= max(np.abs(noise).max(), 1e-9)
    sig += 0.14 * noise * (0.6 + 0.4 * np.sin(2 * np.pi * 0.017 * t + 0.9))

    sig = one_pole_lowpass(sig, 1400.0)
    sig /= max(np.abs(sig).max(), 1e-9)

    fade = int(2.5 * SR)
    env = np.ones(n)
    env[:fade] = np.linspace(0.0, 1.0, fade) ** 1.5
    env[-fade:] = np.linspace(1.0, 0.0, fade) ** 1.5
    sig *= env

    stereo = np.stack([sig, np.roll(sig, 97)], axis=1)
    return stereo


def main() -> None:
    norm_dir = ROOT / "normalized"
    norm_dir.mkdir(exist_ok=True)

    segments = []
    cursor = 0.0
    chunks = []
    silence = np.zeros((int(round(PAUSE * SR)), CH))

    for idx, name in enumerate(PARTS, start=1):
        src = ROOT / name
        if not src.exists():
            raise FileNotFoundError(src)
        dst = norm_dir / f"part{idx}.wav"
        normalize(src, dst)
        audio = read_wav(dst)
        dur = audio.shape[0] / SR
        segments.append(
            {
                "index": idx,
                "source": name,
                "file": str(dst.relative_to(ROOT)),
                "start": round(cursor, 6),
                "duration": round(dur, 6),
                "end": round(cursor + dur, 6),
            }
        )
        chunks.append(audio)
        cursor += dur
        if idx < len(PARTS):
            chunks.append(silence)
            cursor += PAUSE

    voice = np.concatenate(chunks, axis=0)
    total = voice.shape[0] / SR

    full_mp3 = ROOT / "full_voiceover.mp3"
    tmp_voice_wav = ROOT / "full_voiceover.wav"
    write_wav(tmp_voice_wav, voice)
    run(
        [
            FFMPEG, "-hide_banner", "-nostats", "-y", "-i", str(tmp_voice_wav),
            "-c:a", "libmp3lame", "-b:a", "320k", "-ar", str(SR), str(full_mp3),
        ]
    )

    hum = make_hum(total)
    hum_path = ROOT / "ambient_hum.wav"
    write_wav(hum_path, hum)

    voice_rms = float(np.sqrt(np.mean(voice**2)))
    hum_rms = float(np.sqrt(np.mean(hum**2)))
    gain = 0.10 * voice_rms / max(hum_rms, 1e-9)
    mix = voice + hum * gain
    peak = float(np.abs(mix).max())
    if peak > 0.985:
        mix *= 0.985 / peak
    write_wav(ROOT / "final_mix.wav", mix)

    meta = {
        "sample_rate": SR,
        "pause_between_parts": PAUSE,
        "total_duration": round(total, 6),
        "hum_gain": round(gain, 5),
        "parts": segments,
    }
    (ROOT / "segments.json").write_text(json.dumps(meta, indent=2))

    print(json.dumps(meta, indent=2))
    print(f"voice rms={voice_rms:.4f} hum rms={hum_rms:.4f} hum gain={gain:.4f}")


if __name__ == "__main__":
    main()
