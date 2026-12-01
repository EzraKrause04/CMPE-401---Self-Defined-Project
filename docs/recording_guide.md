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

## 2. Make the two ToneX Ones look like one device (Audio MIDI Setup)

Each ToneX One has its own clock, so two of them drift apart slightly over time. macOS can fix
that for you:

1. Open **Audio MIDI Setup** (Spotlight → "Audio MIDI Setup").
2. Click **+** at the bottom left → **Create Aggregate Device**. Rename it **ToneX Pair**.
3. Tick **both** ToneX Ones. Set **Clock Source** to the first one, and turn on
   **Drift Correction** for the second one.
4. Set the sample rate to **48 kHz**.

`prepare_data.py` measures any drift that's left and fixes it anyway, but the less there is
to start with, the better.

## 3. Find your channels and set levels

```bash
python scripts/list_devices.py
```

```bash
python scripts/record.py monitor --device "ToneX Pair"
```

Play, and watch which channel moves:

- The **dry** channel is one of A's channels and reacts to your picking with lots of dynamics.
- The **wet** channel is one of B's channels and sounds compressed (it's the overdrive).

I couldn't check how the ToneX One lays out its USB channels, so this step is how you find
out. Write down the two channel numbers.

**Levels:**
- Your hardest strums should peak around **-12 to -3 dBFS** on both channels, and should
  **never show CLIP**.
- Once you've set the ToneX input levels, **don't change them again**, either during recording
  or later when you play through the model. The overdrive reacts to how hard it's hit, so the
  model is tied to this input level.
- Set the Carbon X **once**, then take a photo of the knobs for your report. Every take uses
  that exact setting.

## 4. Record

```bash
python scripts/record.py live --device "ToneX Pair" --dry-ch 1 --wet-ch 3 --name take01
```

(Use the channel numbers you found in step 3.) Press Ctrl+C to stop.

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

## 5. Optional: re-amp the generated test signal

This is a repeatable benchmark: the exact same input every time.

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

## 6. Prepare the data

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
