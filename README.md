# CMPE 401: Neural capture of a guitar overdrive pedal

A deep learning model that listens to my guitar **before** and **after** my Browne Amplification
**Carbon X** overdrive and learns to sound like the pedal. The trained model runs live on a laptop.

```
record dry + wet  ──►  align & split  ──►  train LSTM / CNN       ──►  .nam file  ──►  play live
 (2× ToneX One)       prepare_data.py       Colab GPU or Mac CPU        NAM plugin / live.py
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

## Results

Recorded about 8 minutes of my own playing in 4 takes (bridge, neck, middle pickup, mixed), split
80/10/10 into train/val/test within each take (6.6 min for training), and scored on
**49.9 s of held-out playing the models never saw**:

| Model | Weights | Test ESR ↓ | Test ESR (pre-emph.) ↓ | Real-time speed (1 CPU thread, M3) | Epochs | Train time |
|---|---|---|---|---|---|---|
| LSTM (RNN) | 2,617 | **0.0014** | 0.0053 | **3.9×** | 190 | 110 min (M3 MacBook Air CPU) |
| WaveNet (dilated CNN) | 42,289 | **0.0013** | **0.0044** | 2.2× | 133 | 25 min (Colab T4 GPU) |
| *Baseline: output = dry guitar* | – | 1.169 | – | – | – | – |

ESR (error-to-signal ratio) is the energy of the error divided by the energy of the real pedal's
output, so 0.0014 means the error is 0.14 % of the signal energy (about −28.5 dB).

![Model comparison](results/comparison.png)

**Key findings**
- **Both models capture the pedal very closely.** Passing the dry guitar straight through scores
  ESR 1.17; both models are over 800× lower, at around 0.0013–0.0014.
- **The tiny LSTM is almost as good as a CNN 16× its size.** The CNN is about 12 % better on ESR
  (and 16 % better on the pre-emphasised, high-frequency-weighted ESR), but needs 16× the weights
  and runs at roughly half the speed on a CPU.
- **The LSTM is the better choice for live use.** It is faster, smaller, and exports to the
  `.nam` format, so it runs in the free NAM plugin.
- **Live, it sounds similar but not identical.** Played through my amp in the NAM app and
  compared with the real pedal over the same signal path, the capture sounded close but not the
  same to my ear, and it needed **+3 dB on NAM's Output knob** to match the pedal's volume.
- **Two cheap interfaces work, if you fix their clocks.** The dry and wet signals were recorded on
  two separate ToneX Ones with separate clocks: about 3,000 samples apart at the start and drifting
  a further 11–12 samples over each 2-minute take. `prepare_data.py` measures both (GCC-PHAT +
  robust line fit) and corrects them, leaving zero residual lag in every take.

The 3-minute presentation video is [`presentation/CMPE401_video.mp4`](presentation/CMPE401_video.mp4).

The full write-up is the technical report, [`report/report.pdf`](report/report.pdf) (figures made by
`scripts/report_figures.py`).

Per-model plots (training curves, waveform overlays, spectra) and metrics are in
[`results/lstm_h24/`](results/lstm_h24) and [`results/wavenet_c16/`](results/wavenet_c16).

**Listen for yourself:** [`examples/`](examples) holds the same 10 s of held-out playing four ways:
`1_dry_guitar.wav`, `2_real_pedal.wav`, `3_lstm_model.wav` and `4_wavenet_model.wav`.

## Trained models (in this repo)

| File | What it is |
|---|---|
| [`models/carbonx_h24.nam`](models/carbonx_h24.nam) | The LSTM in Neural Amp Modeler format. Load it in NAM to play. |
| [`models/lstm_h24.pt`](models/lstm_h24.pt) | The same LSTM as a PyTorch checkpoint (for `scripts/live.py`). |
| [`models/wavenet_c16.pt`](models/wavenet_c16.pt) | The WaveNet-style CNN checkpoint. |

Captured setting: Carbon X at one fixed volume/gain/tone setting, ToneX One input level unchanged
between recording and playing. To reproduce the models from scratch, follow the Quick start below.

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
**My recordings are already in the repo** (`data/raw/`, four 2-minute takes, dry + wet, 48 kHz
32-bit float), so to reproduce my results you can skip straight to step 2. To capture your own
pedal, follow **[docs/recording_guide.md](docs/recording_guide.md)**. It covers wiring, levels and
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
**Option A: NAM (recommended)**
1. Download the free Neural Amp Modeler plugin/app for macOS from neuralampmodeler.com.
2. Plug the guitar into **one** ToneX One (bypassed, **same input level as when recording**)
   and connect it to the Mac over USB.
3. In the NAM standalone app (or as an AU in GarageBand/Logic), set the ToneX One as the input,
   your headphones as the output, and load [`models/carbonx_h24.nam`](models/carbonx_h24.nam) as the model. The model is just the
   pedal, so straight into headphones it sounds fizzy, like any drive pedal with no amp. To sound
   like a real rig, load a cab IR in NAM's IR slot or put an amp sim after it.
4. Expect to raise NAM's **Output by about 3 dB** to match the real pedal's volume (the dry and
   wet signals were recorded on two different ToneX Ones, which likely differ slightly in level).

What I used for the live test: NAM standalone v0.7.13, one ToneX One as both input and output
(128-sample buffer; the ToneX One only offered 44.1 kHz in NAM), output into my amp, and a
pass-through `.nam` file to A/B against the real pedal on the same signal path.

**Option B: our own code**
```bash
python scripts/live.py --model models/lstm_h24.pt --in-device "TONEX One" --in-ch 1 --out-device "External Headphones"
```
Press Enter to switch between the model and your dry guitar. Use `--model models/wavenet_c16.pt`
to play the CNN instead.

> If you hear your dry guitar mixed in, it's probably the ToneX One passing its input through
> to its own output. Listen on the Mac's headphone jack instead.

## Experiments for the report (in the notebook)
Experiment 3 is done (see Results above). Experiments 1 and 2 are set up in the notebook.

1. **Model size vs. accuracy vs. CPU cost:** hidden sizes 8 to 48. Reports test ESR, number
   of parameters, and real-time speed on one CPU thread.
2. **How much audio do you need?** Trains on 15 s up to 4 min of audio.
3. **RNN vs. CNN:** LSTM vs. WaveNet-style dilated convolutions, compared on test ESR, size,
   real-time speed and training time, plus side-by-side audio. The CNN has its own notebook
   section, so it was trained on Colab while the LSTM trained on the Mac. Re-run the table with
   `python scripts/compare_runs.py --runs runs/carbonx_h24 runs/wavenet_c16`.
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
  compare_runs.py     evaluate trained runs side by side -> results/comparison.*
  report_figures.py   figures + extra numbers for the report -> report/figs/
src/pedalcap/       the library
  audio.py            loading, GCC-PHAT alignment, drift correction
  model.py            the LSTM (+ .nam export) and the WaveNet-style CNN
  losses.py           ESR, pre-emphasis, DC loss
  data.py             segmenting audio into batches
  train.py            training loop (TBPTT, early stopping, resumable)
  evaluate.py         test metrics, plots, A/B audio
notebooks/train_colab.ipynb
models/             trained models (.nam + PyTorch checkpoints)
results/            comparison table/chart + per-model metrics and plots
data/raw/           my 4 recorded takes (dry + wet), the training data
examples/           10 s A/B audio clips: dry, real pedal, LSTM, CNN
report/             technical report (IEEE two-column PDF) + its figures
presentation/       the 3-minute presentation video
tests/test_nam_export.py   our .nam export == NAM's own implementation
tests/test_models.py       both models are causal, stream block-by-block correctly, save/load
docs/recording_guide.md
```

## Limitations
- The model captures **one knob setting** at **one input level**. Different gain/tone settings
  need a new capture.
- Live, the capture is close but not identical to the real pedal by ear, and needs a +3 dB output
  boost. No blind listening test has been done.
- During recording, the Carbon X is fed by ToneX One A's buffered output, not straight from the
  pickups. That makes little difference for an overdrive, but it would matter for an old-style fuzz.
- The raw recordings (`data/raw/`, about 180 MB) are in the repo. The processed train/val/test
  files are not, because `prepare_data.py` regenerates them from the raw takes.

## Use of generative AI
As permitted by the course, I used the generative AI assistant Claude from Anthropic
([anthropic.com/claude](https://www.anthropic.com/claude)) to assist with writing the code, repo and writing
the report.
