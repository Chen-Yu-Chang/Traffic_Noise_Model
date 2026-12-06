# Street Noise Monitor - analysis report

Sessions: field 1, 4pm

## 1. Data summary

| start (local) | notes | location | minutes | vehicles | by type |
| --- | --- | --- | --- | --- | --- |
| 2026-11-24 16:11 | field 1, 4pm | Forbes Ave at Tepper | 29.6 | 306 | car 279, bus 14, truck 11, bicycle 2 |


**306 vehicles in 30 min** (10.3 per minute). Median time between vehicles: 3.2 s.

System health: YOLO median **15.0 fps**; microphone measured **15999 Hz**; audio lost **0.50 s** (0.028 % of the audio, filled with silence); CRC errors 19.

Audio level over the whole recording: median **77.0 dB(A)**, L90 (background, exceeded 90 % of the time) 69.7, L10 (peaks) 84.8. *Absolute dB values are only correct after `./nm calibrate`; differences between vehicles are valid either way.*


![traffic](fig1_traffic_per_minute.png)

![timeline](fig2_sound_and_vehicles.png)

## 2. Detection check against hand counts

No hand counts given. Make a CSV like this and run again with `--hand-counts hand_counts.csv`:

```csv
start_local,end_local,cars,heavy
2026-11-24 16:20,2026-11-24 16:30,95,6
```

## 2b. Does the sound line up with the camera?

Averaging the sound level around every isolated vehicle's `t_pass` (the moment it crossed the image centre) shows whether sound and video line up, and which lane the microphone actually hears.

| vehicles | n | loudest moment | rise above ±6 s |
| --- | --- | --- | --- |
| near lane | 36 | +0.25 s | +2.9 dB |
| far lane | 59 | -6.00 s | -1.1 dB |


If the loudest moment is within about ±0.25 s of 0, sound and video are in sync. A small rise means that lane is hard to hear over the background.


![alignment](fig3_sound_around_pass.png)

## 3. How loud is each vehicle type?

Only **isolated** vehicles are used (no other motor vehicle within ±3 s), so each peak belongs to one vehicle: 101 of 306 vehicles.

| type | n | median peak dB(A) | middle 50 % |
| --- | --- | --- | --- |
| car | 88 | 80.7 | 77.9 - 83.4 |
| bus | 8 | 87.3 | 84.2 - 90.9 |
| truck | 4 | 83.1 | 82.2 - 83.6 |
| bicycle | 1 | 71.9 | 71.9 - 71.9 |


- Cars in the **near** lane: median 81.9 dB(A) (n=30)

- Cars in the **far** lane: median 80.2 dB(A) (n=53)

(Lanes split at 9.2 m from the camera.)


![loudness](fig4_peak_by_type.png)

## 4. Per-vehicle model: what makes a vehicle loud?

Linear regression on 95 isolated vehicles with distance + speed (12 buses/trucks). R² = **0.27**, typical error ±4.2 dB.

| effect on peak dB(A) | estimate (dB) | 95 % range |
| --- | --- | --- |
| intercept | +82.19 | [+78.98, +85.41] |
| bus or truck (vs car) | +4.21 | [+1.61, +6.82] |
| per doubling of distance | -1.24 | [-2.16, -0.32] |
| per +10 km/h | +1.28 | [+0.67, +1.89] |


How to read it: holding the other two fixed, a bus/truck is **+4.2 dB** louder than a car; every doubling of distance changes the peak by **-1.2 dB** (sound physics predicts about −3 to −6 dB); +10 km/h changes it by **+1.3 dB**. A wide 95 % range means more data is needed before trusting that number. If the distance effect is much weaker than physics predicts, the far lane is probably masked by other noise (see section 2b): its 'peak' is partly background.


![regression](fig5_peak_vs_distance.png)

## 5. Per-minute model: predicting the street's noise from the traffic

29 complete minutes. The minute's noise level (Leq) rises with the number of vehicles in it (correlation **r = 0.54**). Linear model: *Leq = base + a·(near-lane cars) + b·(far-lane cars) + c·(buses/trucks)*, R² = 0.48.

| each extra vehicle in a minute adds | dB | 95 % range |
| --- | --- | --- |
| per car, near lane | +0.98 | [+0.39, +1.56] |
| per car, far lane | +0.21 | [-0.07, +0.49] |
| per bus/truck | +1.65 | [+0.44, +2.86] |


Tested on minutes it was not trained on (leave-one-out): error **±3.3 dB**, vs. ±4.1 dB for just guessing the average minute - traffic explains part of the noise.


Minutes with very loud short events (>100 dB(A); horn, siren, brakes or something near the mic?). Check the video at these times:

| minute (local) | loudest 125 ms | vehicles |
| --- | --- | --- |
| 16:25 | 108.8 dB(A) | 10 |
| 16:33 | 110.8 dB(A) | 12 |
| 16:36 | 112.5 dB(A) | 21 |


![minute model](fig6_minute_model.png)

## 6a. Counting vehicles with the microphone alone

A vehicle is counted when the dB(A) curve has a peak that stands out by at least **1.0 dB** (tuned on the first half of the recording, tested on the second half). A peak counts as correct if a camera-detected vehicle passed within ±1 s.

| second half (unseen) | value |
| --- | --- |
| vehicles seen by the camera | 166 |
| peaks found by the microphone | 341 |
| precision (peaks that were real vehicles) | 25 % |
| recall (vehicles the microphone caught) | 51 % |
| F1 | 0.33 |


Which vehicles the microphone catches (whole recording):

| group | vehicles | caught by mic |
| --- | --- | --- |
| far | 210 | 50 % |
| near | 83 | 66 % |
| bus | 14 | 43 % |
| car | 279 | 55 % |
| truck | 11 | 64 % |


Vehicles passing close together merge into one peak, and far-lane vehicles are quieter, so recall is the hard part.


**Conclusion:** on a busy two-lane road, separate vehicles can't be counted reliably from loudness peaks alone (many peaks have other causes, and vehicles close together merge). The camera is needed for counting; the microphone measures the noise.

## 6b. Sound-only classifier: car vs. heavy vehicle (bus/truck)

298 vehicle clips labelled by the camera: 274 cars, **24 buses/trucks** (12 of them isolated). The model hears 3 s of sound around the moment the vehicle passed, turned into a spectral fingerprint (48 frequency bands). It is trained and tested with **5 time blocks**: train on 4 blocks, test on the 5th, repeat.

| model | balanced accuracy | heavy found (recall) | heavy correct (precision) | AUC | bal. acc. (isolated only) |
| --- | --- | --- | --- | --- | --- |
| always 'car' (baseline) | 0.50 | 0 % | 0 % | 0.50 | 0.50 |
| loudness only (peak dB) | 0.62 | 62 % | 12 % | 0.65 | 0.67 |
| spectral fingerprint + logistic regression | 0.68 | 50 % | 23 % | 0.75 | 0.65 |
| spectral fingerprint + random forest | 0.52 | 4 % | 33 % | 0.71 | 0.50 |


*Balanced accuracy* averages the hit rate for cars and for heavy vehicles, so always answering 'car' scores 0.50. *AUC* = chance that a random heavy vehicle gets a higher score than a random car (0.5 = guessing, 1.0 = perfect).


Same model trained and tested on one lane at a time (the near lane is much louder at the microphone):

| data | clips | heavy | balanced accuracy | AUC |
| --- | --- | --- | --- | --- |
| near lane only | 82 | 13 | 0.75 | 0.87 |
| far lane only | 206 | 11 | 0.66 | 0.77 |


Best model: **spectral fingerprint + logistic regression**. Confusion table (all test blocks together):

|  | predicted car | predicted heavy |
| --- | --- | --- |
| actual car | 233 | 41 |
| actual heavy | 12 | 12 |


Learning curve (how the AUC grows with more heavy-vehicle training clips):

| heavy clips used for training (≈) | AUC (mean) | spread |
| --- | --- | --- |
| 2 | 0.55 | ±0.07 |
| 3 | 0.60 | ±0.07 |
| 5 | 0.63 | ±0.04 |
| 6 | 0.66 | ±0.03 |
| 10 | 0.68 | ±0.03 |
| 13 | 0.73 | ±0.02 |
| 16 | 0.74 | ±0.02 |
| 19 | 0.75 | ±0.00 |


The curve is **still rising**: more bus/truck clips should still improve the model.


![learning curve](fig7_classifier_learning_curve.png)


---
Generated by `analysis/analyze.py`. Per-vehicle table: `vehicles_with_noise.csv`.
