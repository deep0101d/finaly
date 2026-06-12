"""
Run: python test_mic.py
Tests your microphone and shows all available devices.
"""
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write, read
import tempfile, os

print("=" * 50)
print("  MIC TEST")
print("=" * 50)

# Show all devices
print("\n📋 All audio devices:")
print(sd.query_devices())

print("\n" + "=" * 50)
print("Testing each input device...")
print("=" * 50)

devices = sd.query_devices()
working = []

for i, dev in enumerate(devices):
    if dev['max_input_channels'] > 0:
        try:
            print(f"\n[Device {i}] {dev['name']}")
            # Try recording 1 second
            rec = sd.rec(16000, samplerate=16000, channels=1,
                        dtype='int16', device=i)
            sd.wait()
            volume = np.abs(rec).mean()
            print(f"   Volume level: {volume:.1f}")
            if volume > 5:
                print(f"   ✅ WORKING — picks up sound (volume={volume:.0f})")
                working.append((i, dev['name'], volume))
            elif volume > 0:
                print(f"   ⚠️  Connected but very quiet (volume={volume:.1f}) — try speaking louder")
                working.append((i, dev['name'], volume))
            else:
                print(f"   ❌ No signal detected")
        except Exception as e:
            print(f"   ❌ Error: {e}")

print("\n" + "=" * 50)
if working:
    print("✅ Working devices:")
    for idx, name, vol in sorted(working, key=lambda x: -x[2]):
        print(f"   Device {idx}: {name} (volume={vol:.0f})")
    best = sorted(working, key=lambda x: -x[2])[0]
    print(f"\n👉 Best device: {best[0]} — {best[1]}")
    print(f"\nUpdate RECORDING_DEVICE = {best[0]} in your app_final.py")
else:
    print("❌ No working microphone found.")
    print("   Check Windows sound settings → Input devices")