# CMPE 401: Neural capture of a guitar overdrive pedal

A deep learning model that listens to my guitar **before** and **after** my Browne Amplification
**Carbon X** overdrive and learns to sound like the pedal. The trained model runs live on a laptop.

```
record dry + wet  ──►  align & split  ──►  train LSTM (Colab GPU)  ──►  .nam file  ──►  play live
 (2× ToneX One)       prepare_data.py       notebooks/train_colab       NAM plugin / live.py
```

- **Model:** a single-layer LSTM (24 hidden units, about 2.6k weights) that predicts the pedal's
  output one sample at a time at 48 kHz. This is the approach from Wright, Damskägg & Välimäki,
  *Real-Time Guitar Amplifier Emulation with Deep Learning* (2020).
- **Comparison model:** a WaveNet-style stack of 20 dilated causal 1-D convolutions (about 42k
  weights, sees the last 85 ms), following Damskägg et al., *Deep Learning for Tube Amplifier
  Emulation* (2019). Train it with `--arch wavenet`. This pits a recurrent network (RNN) against a
  convolutional one (CNN) on the same task.
- **Loss:** error-to-signal ratio (ESR) with a pre-emphasis filter, plus a DC term.
- **Live use:** the LSTM exports to the `.nam` format, so you can play it in the free
  [Neural Amp Modeler](https://www.neuralampmodeler.com/) plugin or standalone app. The export
  is tested to match NAM's reference implementation exactly (see `tests/`). There's also a
  pure-Python live player, `scripts/live.py`.

## Quick start

### 0. Set up Python on the Mac (one time)
```bash
python3 -m venv .venv
```
```bash
source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```

### 1. Record
Follow **[docs/recording_guide.md](docs/recording_guide.md)**. It covers wiring, levels and
what to play. Short version:
```bash
python scripts/record.py probe --devices 0 1 --seconds 20
```
```bash
python scripts/record.py live2 --dry-device 1 --dry-ch 1 --wet-device 0 --wet-ch 1 --name take01 --seconds 125
```

### 2. Prepare the data
```bash
python scripts/prepare_data.py
```
Check `data/processed/report.json` and `alignment.png`, then upload `data/processed/` to Google
Drive as `MyDrive/carbonx/processed/`.

### 3. Train on Colab
Open `notebooks/train_colab.ipynb` in Colab: File → Open notebook → GitHub tab → paste this
repo's URL. Set Runtime → T4 GPU, then run all cells. You get `carbonx_h24.nam` plus plots and
A/B audio in `MyDrive/carbonx/runs/`. If Colab disconnects, re-run the cells and training resumes.

Training also works on the Mac's CPU (about 5-6 s per epoch per minute of training audio on an M3):
```bash
PYTHONPATH=src python -m pedalcap.train --data data/processed --out runs/carbonx
```
```bash
PYTHONPATH=src python -m pedalcap.evaluate --run runs/carbonx --data data/processed
```

### 4. Play it live
**Option A: NAM (recommended, lowest latency)**
1. Download the free Neural Amp Modeler plugin/app for macOS from neuralampmodeler.com.
2. Plug the guitar into **one** ToneX One (bypassed, **same input level as when recording**)
   and connect it to the Mac over USB.
3. In the NAM standalone app (or as an AU in GarageBand/Logic), set the ToneX One as the input,
   your headphones as the output, and load `carbonx_h24.nam` as the model. The model is just the
   pedal, so straight into headphones it sounds fizzy, like any drive pedal with no amp. To sound
   like a real rig, load a cab IR in NAM's IR slot or put an amp sim after it.

**Option B: our own code**
```bash
python scripts/live.py --model runs/carbonx_h24/best.pt --in-device "TONEX One" --in-ch 1 --out-device "External Headphones"
```
Press Enter to switch between the model and your dry guitar. (`best.pt` is in the same Drive
folder as the `.nam` file.)

> If you hear your dry guitar mixed in, it's probably the ToneX One passing its input through
> to its own output. Listen on the Mac's headphone jack instead.

## Experiments for the report (in the notebook)
1. **Model size vs. accuracy vs. CPU cost:** hidden sizes 8 to 48. Reports test ESR, number
   of parameters, and real-time speed on one CPU thread.
2. **How much audio do you need?** Trains on 15 s up to 4 min of audio.
3. **RNN vs. CNN:** LSTM vs. WaveNet-style dilated convolutions (the CNN has its own notebook section, so it can be trained on Colab while the LSTM trains on the Mac), compared on test ESR, size,
   real-time speed and training time, plus side-by-side audio.
4. Ideas if you want more:
   - **Phone mic vs. direct capture:** record the amp with your phone at the same time, train
     on that, and compare. This shows why recording direct matters.
   - **Blind A/B listening test:** play friends `test_target.wav` vs. `test_model.wav` and see
     if they can tell which is the real pedal.

## Repo layout
```
scripts/            things you run on the Mac
  list_devices.py     show audio devices / channel counts
  record.py           monitor levels, record live takes, or re-amp a file
  make_test_signal.py optional sweeps/noise/plucks test signal
  prepare_data.py     align dry/wet (offset + clock drift), trim, split train/val/test
  live.py             real-time playback through a trained model
src/pedalcap/       the library
  audio.py            loading, GCC-PHAT alignment, drift correction
  model.py            the LSTM (+ .nam export) and the WaveNet-style CNN
  losses.py           ESR, pre-emphasis, DC loss
  data.py             segmenting audio into batches
  train.py            training loop (TBPTT, early stopping, resumable)
  evaluate.py         test metrics, plots, A/B audio
notebooks/train_colab.ipynb
tests/test_nam_export.py   our .nam export == NAM's own implementation
tests/test_models.py       both models are causal, stream block-by-block correctly, save/load
docs/recording_guide.md
```

## Limitations
- The model captures **one knob setting** at **one input level**. Different gain/tone settings
  need a new capture.
- During recording, the Carbon X is fed by ToneX One A's buffered output, not straight from the
  pickups. That makes little difference for an overdrive, but it would matter for an old-style fuzz.
- Recording audio isn't stored in git (see `.gitignore`). It lives on Google Drive.
