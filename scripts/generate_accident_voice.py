"""Generate accident warning audio — run: python scripts/generate_accident_voice.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.alert_sound import ALERT_SOUND_PATH, build_voice_alert

if __name__ == "__main__":
    # Force regenerate
    for p in Path("assets").glob("*alert*"):
        p.unlink(missing_ok=True)
    Path("assets/voice_warning.mp3").unlink(missing_ok=True)
    Path("assets/siren_beep.wav").unlink(missing_ok=True)

    result = build_voice_alert()
    print(f"Generated: {result} ({result.stat().st_size // 1024} KB)")
