"""Generate a placeholder speech sample WAV for live adapter tests."""
import wave, struct, math

sr = 16000
dur = 2.0
n = int(sr * dur)
frames = bytearray()
for i in range(n):
    t = i / sr
    amp = 0.4 * (0.5 + 0.5 * math.sin(2 * math.pi * 3 * t))
    val = int(32767 * amp * math.sin(2 * math.pi * 220 * t))
    frames += struct.pack("<h", val)
with wave.open("/tmp/test_speech.wav", "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(sr)
    w.writeframes(bytes(frames))
print("created /tmp/test_speech.wav")
