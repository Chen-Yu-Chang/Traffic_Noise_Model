# Poster data sheet: text, numbers and figures for each box

Every number below comes from the step outputs of this run. Text in bullets can be pasted into the poster as it stands.

## Top numbers

| Number | Caption |
| --- | --- |
| 1,113 | vehicles labelled, two sessions |
| AUC 0.86 | bus vs car from audio alone, on the test set |
| +6 dB | a bus against a car in the same lane |

## Data: label review

- Two sessions, 108 min: 1,035 cars, 72 buses, 6 trucks
- Camera labels audited against video: 8 buses or trucks stored as "car", 11 buses not logged at all
- SUVs, pickups and vans counted as car; shuttles as bus
- Optional: the camera stores the majority class over the whole track, so a bus first seen far away is logged as a car

## Data: chronological split (two bars)

| Recording | Training minutes | Test minutes | Training cars / buses / trucks | Test cars / buses / trucks |
| --- | --- | --- | --- | --- |
| day 1 (24 Nov) | 21.6 | 8.0 | 204 / 15 / 1 | 79 / 5 / 0 |
| day 2 (1 Dec) | 57.4 | 21.4 | 609 / 36 / 2 | 143 / 16 / 3 |
| both | 79.0 | 29.4 | 813 / 51 / 3 | 222 / 21 / 3 |

Bar text: Day 1 - model fitting: first 21.6 min, test: last 8.0 min. Day 2 - model fitting: first 57.4 min, test: last 21.4 min.

## Modeling: table

| Task | Method | Pipeline |
| --- | --- | --- |
| Bus vs car | Spectral model | 48 frequency bands + 4 level features -> logistic regression |
|  | PANNs, no training | pretrained "Bus" score, no site training |
|  | PANNs + classifier | embeddings -> logistic regression on our labels |
| Noise by vehicle type | Pass-by level | loudest moment of each pass -> compare buses with cars |

Note under the table: PANNs: audio network pretrained on AudioSet. All models use 3 s of raw audio around each pass. Trained on the first part of both recordings; tested once on the last part.

## Result A - Vehicle classification (bus vs car)

![Poster figure A. Points: AUC; bars: 95% bootstrap intervals; all methods on the same test set. AUC: 0.5 = chance, 1.0 = perfect.](fig_resultA_methods.png)

Poster figure A. Points: AUC; bars: 95% bootstrap intervals; all methods on the same test set. AUC: 0.5 = chance, 1.0 = perfect.

- Spectral model: 19 of 21 buses found; 58 of 222 cars flagged
- Simple spectral model matches the pretrained network (PANNs + classifier 0.86)
- Train on one day, test on the other: 0.90 and 0.82

## Result B - Who is the noise source?

![Poster figure B. Pass-by level on the test set of each day, relative to the median car of that day; each bus is one point.](fig_resultB_testset.png)

Poster figure B. Pass-by level on the test set of each day, relative to the median car of that day; each bus is one point.

- 20 of 21 buses are louder than the median car
- Median bus is 9 dB (day 1, n = 5) and 7 dB (day 2) louder than the median car
- Same lane, all data: +6.5 dB (near lane), +6.1 dB (far lane)

## Conclusion (wording changes)

- "how much traffic passes, which vehicle types, and how loud each one is" -> "which vehicle types pass, and how much louder each type is than a car"
- Remove "truck routes" from the list of actions
- Flow step 2: "Count & classify" -> "Classify & measure"

## Limitations and next steps

- One site, two evenings; microphone not calibrated, so levels are relative
- Trucks: Only 6 trucks in 108 min; not detectable yet (trained model AUC 0.54 [0.28, 0.81] with time blocks, 0.79 [0.59, 0.94] with each truck left out). Public truck recordings mixed into our audio did not help: equally processed public car clips were called truck about as often (3 of 8 against 5 of 8 trucks; truck vs public cars AUC 0.62 [0.33, 0.92]).
- Counting vehicles from audio follows the trend only (r = 0.62 per 30 s); vehicles idling at the traffic light are audible but not labelled
- Next: record at delivery hours for trucks. Audio-only streaming without the camera, preliminary: depending on the alarm level, 12 to 19 of 21 buses raised an alarm while in view, with 0.51 to 1.29 false alarms per minute.
