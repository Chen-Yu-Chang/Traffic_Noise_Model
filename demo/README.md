# "Bus or car?" live demo

The bus-vs-car sound model from the analysis, running live: a clip of a real pass from the
**test set** (never used in training) plays into the microphone, and the page shows what the
model hears and decides.

| File | What it is |
|---|---|
| `features.py` | Sound features (copied line for line from `analysis_v2/common.py`), the model, the live detector |
| `prepare_demo.py` | Trains the model on the training part, saves `bus_model.json`, cuts quiz clips from the test part |
| `live_demo.py` | The demo web page (offline from files, or `--mic` live from the ESP32) |
| `jetson_demo.sh` | Starts the live version on the Jetson |
| `laptop_demo.sh` | `offline` / `live` / `deploy` from the laptop |
| `bus_model.json` | The trained model (plain numbers; the Jetson only needs numpy) |
| `clips/` | `quiz_XX.wav` + `answers.json` (made by `prepare_demo.py`) |

## 1. Make the clips (once, on the computer that has the field audio)

The folder layout the analysis expects: `Traffic_Noise_Monitor/analysis_v2/` (with `common.py`)
and `Traffic_Noise_Monitor/data/audio/` (the field WAV + CSV files). Put `demo/` in `Traffic_Noise_Monitor/`, then:

    python demo/prepare_demo.py --analysis analysis_v2

It prints the test AUC (about 0.86) and, for every clip, what the camera said and what the model says.
Already done for the 10 clips included. Options: `--n-bus 5 --n-car 5`, `--seed 2` (another random pick), `--car-false-alarm 0.15` (stricter threshold).

## 2. Run it

    demo/laptop_demo.sh offline     # no hardware needed (rehearsal, backup)
    demo/laptop_demo.sh live        # Jetson + ESP32 mic; the page opens on the laptop

For `live`: stop any recording first (`./laptop.sh stop`), put a speaker next to the microphone,
and connect the laptop's sound to that speaker. Press Play on a clip, wait for the verdict, press Reveal.

## How it decides

The quiz clips are 10 s long and centred on the moment the camera saw the vehicle pass. When you press Play,
the page tells the Jetson; 1.5 s after the pass reaches the microphone, the Jetson takes the 3 s centred on the
pass (exactly how the training clips were cut), computes the 52 features of the analysis and gives the verdict.
`--latency 0.25` is the assumed delay from Play to the microphone; the verdicts do not change for errors up to
about +-0.5 s. The orange line on the page is the same model run every 0.5 s on the newest 3 s, for show.

The model is the "spectrum shape only" one (48 bands, test AUC 0.87), which ignores loudness, so the speaker
volume does not change the answer. Without a clip playing, the page still reacts to sounds near the microphone
(a vehicle is assumed when the loudest moment stands out by `--gate-db 6` dB), but that free mode was not evaluated.
