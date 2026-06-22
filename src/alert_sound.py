"""Warning / accident-style alert audio for drowsiness detection."""

import math
import shutil
import struct
import time
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
ALERT_SOUND_PATH = ASSETS_DIR / "accident_alert.wav"
ALERT_SOUND_MP3 = ASSETS_DIR / "accident_alert.mp3"
VOICE_ONLY_MP3 = ASSETS_DIR / "voice_warning.mp3"

# Throttle for one-shot Audio replay (optional backup)
ALERT_COOLDOWN_SEC = 4.0

# Cached base64 for looped HTML audio (reliable in streaming + HF Spaces)
_alert_html_b64: str | None = None


class AlertSoundManager:
    """Tracks alert state; drives looping HTML audio for live webcam."""

    def __init__(self, enabled: bool = True, cooldown_sec: float = ALERT_COOLDOWN_SEC):
        self.enabled = enabled
        self.cooldown_sec = cooldown_sec
        self._was_alert = False
        self._in_alert = False
        self._last_play_time = 0.0

    def reset(self):
        self._was_alert = False
        self._in_alert = False
        self._last_play_time = 0.0

    def get_html_update(self, is_alert: bool):
        """
        Return gr.update HTML for looping alert, gr.skip() to leave UI unchanged,
        or clear when alert ends.
        """
        import gradio as gr

        if not self.enabled:
            return gr.skip()

        if is_alert:
            if not self._in_alert:
                self._in_alert = True
                return gr.update(value=get_loop_alert_html(), visible=True)
            return gr.skip()

        if self._in_alert:
            self._in_alert = False
            self._was_alert = False
            return gr.update(value="", visible=True)

        return gr.skip()

    def get_audio_path(self, is_alert: bool) -> str | None:
        """One-shot audio path for image upload tab (with cooldown replay)."""
        sound = _resolve_alert_file()
        if not self.enabled or not is_alert or sound is None:
            self._was_alert = is_alert
            return None

        now = time.time()
        should_play = (not self._was_alert) or (now - self._last_play_time >= self.cooldown_sec)
        self._was_alert = is_alert
        if should_play:
            self._last_play_time = now
            return _playback_copy(sound)
        return None


def _playback_copy(source: Path) -> str:
    """Unique copy so Gradio/browser retriggers autoplay."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time() * 1000)
    dest = ASSETS_DIR / f"playback_{stamp}.wav"
    shutil.copy2(source, dest)
    # Keep only recent copies
    for old in sorted(ASSETS_DIR.glob("playback_*.wav"))[:-5]:
        old.unlink(missing_ok=True)
    return str(dest.resolve())


def get_loop_alert_html() -> str:
    """HTML with embedded looping alert audio (works in live stream)."""
    global _alert_html_b64
    if _alert_html_b64 is None:
        sound = _resolve_alert_file()
        if sound is None:
            ensure_alert_sound()
            sound = _resolve_alert_file()
        import base64
        _alert_html_b64 = base64.b64encode(sound.read_bytes()).decode("ascii")

    return f"""
<div style="padding:12px;background:#b71c1c;color:#fff;border-radius:8px;margin-top:8px;">
  <strong>🔊 ACCIDENT WARNING — STAY AWAKE!</strong>
  <audio autoplay loop controls style="width:100%;margin-top:8px;">
    <source src="data:audio/wav;base64,{_alert_html_b64}" type="audio/wav"/>
  </audio>
  <p style="margin:8px 0 0;font-size:0.9em;">Looping until you are alert again.</p>
</div>
"""


def _resolve_alert_file() -> Path | None:
    """Pick best available alert audio (mixed wav > mp3 > voice only)."""
    for path in (ALERT_SOUND_PATH, ALERT_SOUND_MP3, VOICE_ONLY_MP3):
        if path.exists() and path.stat().st_size > 500:
            return path
    return None


def generate_accident_alert_wav(path: Path = ALERT_SOUND_PATH, duration_sec: float = 2.5) -> Path:
    """
    Generate an urgent accident-warning siren (horn + alarm tones).
    Replace this file with your own MP3/WAV for a custom crash voice clip.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = 22050
    n_samples = int(sample_rate * duration_sec)

    samples = []
    for i in range(n_samples):
        t = i / sample_rate
        # Emergency horn pattern (two alternating tones)
        horn = 0.45 * math.sin(2 * math.pi * 440 * t) + 0.35 * math.sin(2 * math.pi * 554 * t)
        # Fast siren sweep
        siren_freq = 600 + 400 * math.sin(2 * math.pi * 2.5 * t)
        siren = 0.4 * math.sin(2 * math.pi * siren_freq * t)
        # Pulsing envelope (alarm rhythm)
        pulse = 0.5 + 0.5 * math.sin(2 * math.pi * 4 * t)
        # Low rumble (impact undertone)
        rumble = 0.15 * math.sin(2 * math.pi * 80 * t)

        value = (horn + siren + rumble) * pulse
        # Fade in/out to avoid clicks
        fade = min(1.0, t / 0.05, (duration_sec - t) / 0.1)
        value = max(-1.0, min(1.0, value * fade))
        samples.append(int(value * 32767 * 0.85))

    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    return path


def _generate_spoken_wav(path: Path) -> None:
    """Windows/macOS offline TTS → WAV (no ffmpeg required)."""
    import pyttsx3

    text = (
        "Critical warning! Driver drowsiness detected! "
        "Wake up immediately! You are at risk of an accident!"
    )
    engine = pyttsx3.init()
    engine.setProperty("rate", 175)
    engine.setProperty("volume", 1.0)
    # Prefer a clear English voice on Windows
    for voice in engine.getProperty("voices"):
        if "english" in voice.name.lower() or "david" in voice.name.lower() or "zira" in voice.name.lower():
            engine.setProperty("voice", voice.id)
            break
    path.parent.mkdir(parents=True, exist_ok=True)
    engine.save_to_file(text, str(path))
    engine.runAndWait()


def _read_wav_samples(path: Path) -> tuple[list[int], int, int]:
    with wave.open(str(path), "r") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    sw = 2
    n = len(frames) // sw
    samples = list(struct.unpack(f"<{n}h", frames))
    if ch == 2:
        samples = samples[::2]
    return samples, sr, ch


def _write_wav(path: Path, samples: list[int], sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def _resample_linear(samples: list[int], src_sr: int, dst_sr: int) -> list[int]:
    if src_sr == dst_sr or not samples:
        return samples
    ratio = dst_sr / src_sr
    out_len = int(len(samples) * ratio)
    out = []
    for i in range(out_len):
        src_i = i / ratio
        i0 = int(src_i)
        i1 = min(i0 + 1, len(samples) - 1)
        frac = src_i - i0
        val = samples[i0] * (1 - frac) + samples[i1] * frac
        out.append(int(max(-32767, min(32767, val))))
    return out


def _concat_wavs(parts: list[tuple[list[int], int]], silence_ms: int = 150) -> tuple[list[int], int]:
    """Concatenate mono wav parts with silence gaps."""
    if not parts:
        return [], 22050
    sr = parts[0][1]
    gap = [0] * int(sr * silence_ms / 1000)
    merged: list[int] = []
    for i, (samples, part_sr) in enumerate(parts):
        chunk = _resample_linear(samples, part_sr, sr) if part_sr != sr else samples
        if i > 0:
            merged.extend(gap)
        merged.extend(chunk)
    return merged, sr


def build_voice_alert() -> Path:
    """Generate spoken warning + siren using offline TTS + pure WAV mix."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    siren_wav = ASSETS_DIR / "siren_beep.wav"
    voice_wav = ASSETS_DIR / "voice_warning.wav"

    generate_accident_alert_wav(siren_wav, duration_sec=0.75)

    # Try Edge TTS mp3 first, else pyttsx3 wav
    voice_samples, voice_sr = None, 22050
    try:
        import asyncio
        import edge_tts
        mp3_tmp = ASSETS_DIR / "_voice_tmp.mp3"

        async def _tts():
            text = (
                "Critical warning! Driver drowsiness detected! "
                "Wake up immediately! You are at risk of an accident!"
            )
            await edge_tts.Communicate(text, "en-US-GuyNeural", rate="+10%").save(str(mp3_tmp))

        asyncio.run(_tts())
        try:
            from pydub import AudioSegment
            seg = AudioSegment.from_file(str(mp3_tmp))
            tmp_wav = ASSETS_DIR / "_voice_tmp.wav"
            seg.export(str(tmp_wav), format="wav")
            voice_samples, voice_sr, _ = _read_wav_samples(tmp_wav)
            mp3_tmp.unlink(missing_ok=True)
            tmp_wav.unlink(missing_ok=True)
        except Exception:
            if mp3_tmp.exists():
                shutil.copy2(mp3_tmp, ALERT_SOUND_MP3)
                mp3_tmp.unlink(missing_ok=True)
                return ALERT_SOUND_MP3
    except Exception:
        pass

    if voice_samples is None:
        _generate_spoken_wav(voice_wav)
        voice_samples, voice_sr, _ = _read_wav_samples(voice_wav)

    siren_samples, siren_sr, _ = _read_wav_samples(siren_wav)
    combined, sr = _concat_wavs([
        (siren_samples, siren_sr),
        (voice_samples, voice_sr),
        (siren_samples, siren_sr),
    ], silence_ms=120)
    _write_wav(ALERT_SOUND_PATH, combined, sr)
    return ALERT_SOUND_PATH


def ensure_alert_sound() -> Path:
    """Ensure alert audio exists; generate voice+siren if missing."""
    existing = _resolve_alert_file()
    if existing is not None:
        return existing
    try:
        return build_voice_alert()
    except Exception:
        generate_accident_alert_wav()
        return ALERT_SOUND_PATH
