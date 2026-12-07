# Recording guide

The model can only be as good as the recordings, and recording is where most capture projects go
wrong. Read this once before you plug anything in.

## 1. Wiring (two ToneX Ones)

```
                 ┌──────────── USB-C ─────────────┐
                 │                                ▼
Guitar ──► [ToneX One A] ──► [Carbon X] ──► [ToneX One B]        MacBook
           (bypassed)        (your fixed    (bypassed)   ── USB-C ──►
           records DRY        setting)      records WET
```

- **A** and **B** both stay **bypassed** (or on an empty preset with everything off), so neither
  colors the sound. A records your dry guitar and passes it on to the Carbon X. B records what
  comes out of the Carbon X.
- Power both ToneX Ones and the Carbon X as usual. Plug both ToneX Ones into the Mac.
- To hear yourself while recording, plug headphones or an amp into **B's output**.

## 2. Find which ToneX One is which

No Aggregate Device is needed: the scripts record from the two ToneX Ones as two separate
devices, and `prepare_data.py` fixes the small start offset and clock drift between them
(measured on the real setup: about 3000 samples of offset and about 11 samples of drift per
2-minute take, both fully corrected).

```bash
python scripts/list_devices.py
```

Both show up as "ToneX One" (2 inputs each; channels 1 and 2 carry the same mono signal),
so you tell them apart by device number. Play for ~20 s while this runs:

```bash
python scripts/record.py probe --devices 0 1 --seconds 20
```

**Don't assume device 0 is the first pedal in the chain.** In the real setup device **1**
was the dry ToneX One (A) and device **0** was the wet one (B). How to tell:
- **Wet** (after the Carbon X) is usually **louder**, has a **lower crest** value (squashed peaks)
  and less difference between soft and hard playing.
- If both look identical, the Carbon X is off or bypassed.
- If unsure, unplug the Carbon X's output cable for a second: the wet one goes silent.

**Levels:**
- Your hardest strums should peak around **-12 to -3 dBFS** on both channels, and should
  **never show CLIP**.
- Once you've set the ToneX input levels, **don't change them again**, either during recording
  or later when you play through the model. The overdrive reacts to how hard it's hit, so the
  model is tied to this input level.
- Set the Carbon X **once**, then take a photo of the knobs for your report. Every take uses
  that exact setting.

## 3. Record

```bash
python scripts/record.py live2 --dry-device 1 --dry-ch 1 --wet-device 0 --wet-ch 1 --name take01_bridge --seconds 125
```

(Use the device numbers you found in step 2. They can change if you unplug and replug, so
check again in a new session.) What was recorded for this project:

| Take | Pickup | Content |
|---|---|---|
| take01_bridge | bridge | style cycle x2: chords, single notes, palm mutes, soft picking, bends, ring-outs |
| take02_neck | neck | same cycle x2 |
| take03_middle | middle/both | same, partly with the guitar volume rolled back |
| take04_mixed | mixed | real riffs and songs |

Cycle through the styles **within** every take: the last 20% of each take becomes
validation/test data, so it should contain the same mix as the rest.

**Aim for 3-4 takes of about 2 minutes each, so 6-8 minutes in total.** Each take:

1. **Starts with 4-5 sharp muted-string "chucks"** with a short gap between them. These give
   the alignment step clean transients to lock onto.
2. **Covers everything you actually play.** Variety matters more than length:
   - single notes all over the neck, from low E to the high frets
   - open chords, power chords and barre chords
   - palm mutes, and hard vs. soft picking, including some very quiet playing
   - notes and chords left to ring all the way out into silence (this teaches the decay/noise floor)
   - bends, vibrato and slides
   - neck and bridge pickups, and the guitar volume knob rolled back
3. **Ends with a couple of seconds of silence.**

Don't worry about playing perfectly; mistakes are just more data. `prepare_data.py` uses the
first 80% of every take for training and keeps the last 20% for validation and testing. So end
each take with "typical" playing too, not just noodling.

## 4. Optional: re-amp the generated test signal

This is a repeatable benchmark: the exact same input every time. It plays out of one ToneX One
and records on the other in sync, so unlike `live2` it **does** need an Aggregate Device
(Audio MIDI Setup → + → Create Aggregate Device, tick both ToneX Ones, name it "ToneX Pair").

```bash
python scripts/make_test_signal.py --out data/test_signal.wav --peak 0.5
```

```bash
python scripts/record.py reamp --device "ToneX Pair" --play data/test_signal.wav --out-ch 1 --wet-ch 3 --name testsig
```

Here the Mac plays the signal out of ToneX One **A**'s output into the Carbon X (unplug the
guitar from A first). Use the monitor step to match levels: the played signal should hit the
Carbon X about as hard as your guitar does. If it's much quieter or louder, change `--peak` or
`--out-gain-db`. This step depends on the ToneX One sending computer audio to its output jack,
which you'll find out the first time you try it.

## 5. Prepare the data

```bash
python scripts/prepare_data.py
```

Then check:
- `data/processed/report.json`: each take's `residual_lag_after_fix` should be within ±2
  samples, `chunks_agreeing` should be most of the chunks, and nothing should be clipping.
- `data/processed/alignment.png`: each take should show a flat (or straight sloped) line of
  dots. Scattered dots mean the dry and wet don't match, usually because the wrong channel was
  picked.

Then upload the `data/processed` folder to Google Drive as `MyDrive/carbonx/processed`.
