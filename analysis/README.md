# analysis_v2 - both recordings, bus vs car

```
conda activate panns
pip install soundfile            # once; only step 5 needs it
cd D:\tnm\tnm\Traffic_Noise_Monitor\analysis_v2
python run_all.py
```

About 4 minutes on the first run (audio features are cached afterwards). Each step can also be run alone, e.g.
`python step3_noise_source\run.py`; `python run_all.py --from 3` starts at step 3. Results go to `<step>/out/`.

## Steps

| # | Folder | Question | Main outputs |
|---|---|---|---|
| 1 | `step1_data_labels` | What was recorded, how is it split, were the camera labels right? | `data.csv`, `split.csv`, `label_audit.csv`, cached features |
| 2 | `step2_bus_vs_car` | Can audio alone tell a bus from a car? | `methods.csv`, `robustness.csv`, `fig_resultA_methods.png` (poster A) |
| 3 | `step3_noise_source` | Which vehicle type is the louder source? | `test_set_by_day.csv`, `same_lane.csv`, `fig_resultB_testset.png` (poster B) |
| 4 | `step4_trucks` | Can the six trucks be found? | `trucks.csv`, `fig_truck_low_frequency.png` |
| 5 | `step5_public_truck_clips` | Do public truck recordings help? (with a control) | `public_truck_clips.csv`, `mixed_examples/` |
| 6 | `step6_counting` | Can audio count vehicles? | `counting.csv`, `fig_counting.png` |
| 7 | `step7_streaming` | Does it work without the camera at run time? (preliminary) | `streaming.csv`, `alarms.csv`, `fig_streaming_example.png` |
| - | `report` | Everything in three documents | `REPORT_full`, `POSTER_data`, `EVIDENCE` (.html and .md) + all figures |

## The three documents (`report/out/`)

- `REPORT_full.html` - the complete analysis.
- `POSTER_data.html` - for each box of the poster: the text and numbers to paste, and the two poster figures.
- `EVIDENCE.html` - ten likely questions, each with a one-sentence answer and the table or figure behind it.

## Inputs (all read only)

- `labels/field1|field2/vehicle_events_reviewed.csv` - reviewed labels, copied from `../analysis/labels` after the second review.
  Replace them and delete `step1_data_labels/out/features_*.npz` if the labels change.
- `labels/alarm_review.csv` - 12 audio alarms checked against video by hand (used by step 7).
- `../data/audio/` - field WAV and CSV files.
- `../analysis/prep/out/` and `out_field2/` `panns_*.npz` - PANNs outputs from the first analysis folder; PANNs rows are left out when missing.
- `../data/external/IDMT_subset_16k/` - public clips for step 5 (or set `TNM_IDMT_DIR`); step 5 skips itself when missing.

## Protocol (details at the top of `common.py`)

- Classes: car (incl. SUVs, pickups, vans), bus (incl. shuttles), truck.
- Test set: last 8 minutes of day 1 and last fifth of the events of day 2. Scored once per model.
- Model choice: time-block validation inside the training part only.
- All models use raw audio. Features and classifier are the same as step 3 of the first analysis folder.
- Step 7 is preliminary: the test audio was examined several times while it was developed.

Nothing here changes `../analysis`, the labels there, or any data file.
