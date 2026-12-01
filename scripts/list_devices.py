"""Step 1: show every audio device the Mac sees, with its channel counts.

    python scripts/list_devices.py

Look for your two ToneX Ones, or (better) the Aggregate Device you made from them
in Audio MIDI Setup. Note its name and how many input/output channels it has.
"""
import sounddevice as sd

print(sd.query_devices())
print("\n> = default input, < = default output")
print("Channel numbers in the other scripts start at 1.")
