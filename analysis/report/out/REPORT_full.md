# Vehicle-level traffic noise monitoring: complete analysis of both recordings

## 1. Summary

- **Data.** Two evening recordings at one kerb, 108 minutes: 1,035 cars, 72 buses, 6 trucks. The camera gives the label and the time of each pass; every model uses audio only.
- **A microphone alone tells buses from cars.** On the test set (21 buses, 222 cars): AUC 0.86 [0.80, 0.92]; 19 buses found with 58 cars flagged. Trained on one day and tested on the other: 0.90 [0.87, 0.93] and 0.82 [0.75, 0.89].
- **Buses are the louder source per pass.** Buses are 6.5% of vehicles. In the same lane a bus is 6.5 [5.0, 8.5] dB (near) and 6.1 [4.2, 7.6] dB (far) louder than a car. On the test set 20 of 21 buses are louder than the median car.
- **Counting follows the trend only.** r = 0.62 per 30 s, mean error 2.16 vehicles against 2.98 for guessing the mean.
- **Trucks are not separable yet.** Only 6 trucks in 108 min; not detectable yet (trained model AUC 0.54 [0.28, 0.81] with time blocks, 0.79 [0.59, 0.94] with each truck left out).
- **Public truck recordings do not fill the gap.** Public truck recordings mixed into our audio did not help: equally processed public car clips were called truck about as often (3 of 8 against 5 of 8 trucks; truck vs public cars AUC 0.62 [0.33, 0.92]).
- **Without the camera at run time.** Audio-only streaming without the camera, preliminary: depending on the alarm level, 12 to 19 of 21 buses raised an alarm while in view, with 0.51 to 1.29 false alarms per minute.

## 2. Sensors and data

Camera node: Intel D455 with YOLO11n and ByteTrack on a Jetson Orin; it logs one event per tracked vehicle (class, lane, speed, time it crosses the count line). Microphone node: INMP441 MEMS microphone on an ESP32, 16 kHz. The microphone is not calibrated: differences between vehicles are meaningful, absolute decibels are not.

| Recording | Minutes | Cars | Buses | Trucks |
| --- | --- | --- | --- | --- |
| day 1 (24 Nov) | 30 | 283 | 20 | 1 |
| day 2 (1 Dec) | 79 | 752 | 52 | 5 |
| both | 108 | 1035 | 72 | 6 |

| Recording | Training minutes | Test minutes | Training cars / buses / trucks | Test cars / buses / trucks |
| --- | --- | --- | --- | --- |
| day 1 (24 Nov) | 21.6 | 8.0 | 204 / 15 / 1 | 79 / 5 / 0 |
| day 2 (1 Dec) | 57.4 | 21.4 | 609 / 36 / 2 | 143 / 16 / 3 |
| both | 79.0 | 29.4 | 813 / 51 / 3 | 222 / 21 / 3 |

Test set: the last 8 minutes of day 1 and the last fifth of the events of day 2. Cars include SUVs, pickups and vans; buses include shuttles; bicycles, motorcycles and one advertising truck are left out.

### 2.1 Label audit against video

The camera stores the majority class over the whole track, so a bus first seen far away can be stored as a car, and after dark some buses are not tracked at all.

| Label check against video | Events |
| --- | --- |
| Camera said car, video shows a bus | 7 |
| Camera said car, video shows a truck | 1 |
| Buses the camera did not log at all (added from video) | 11 |
| Camera said truck, video shows a bus | 6 |
| Camera said truck, video shows a car, SUV, pickup or van | 14 |
| Camera said truck, video shows a truck | 5 |
| Camera said bus, video shows a bus | 48 |

## 3. Models

- **Input.** 3 s of raw audio around the time the vehicle crosses the count line.
- **Spectral model.** 48 mel-band spectrum-shape values (50 to 8000 Hz, loudest 0.3 s, mean over bands removed) and 4 level values; standardise, 16 principal components, logistic regression (C = 0.05, classes weighted equally).
- **PANNs.** CNN14 pretrained on AudioSet: its 'Bus' output with no training, and its 2048-value embedding with the same classifier.
- **Protocol.** Models are compared by time-block validation inside the training part; the test set is scored once per model.

## 4. Results

### 4.1 Bus vs car (step 2)

![Figure 1. Bus vs car on the test set, three methods.](fig_resultA_methods.png)

Figure 1. Bus vs car on the test set, three methods.

| Method | Chosen on validation | On the poster | Trained on our data | Validation AUC (training part) | Test AUC | Buses found, cars flagged | Same at 10% false alarms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Spectral model (48 bands + 4 level features) | yes | yes | yes | 0.92 [0.89, 0.94] | 0.86 [0.80, 0.92] | 19/21, 58/222 | 14/21, 34/222 |
| Spectrum shape only (48 bands) |  |  | yes | 0.89 [0.86, 0.92] | 0.86 [0.80, 0.93] | 18/21, 72/222 | 13/21, 28/222 |
| Level only (4 features) |  |  | yes | 0.85 [0.79, 0.90] | 0.84 [0.76, 0.90] | 18/21, 50/222 | 10/21, 31/222 |
| PANNs, no training (raw audio) |  | yes | no | 0.80 [0.72, 0.86] | 0.82 [0.71, 0.92] | 17/21, 54/222 | 13/21, 23/222 |
| PANNs + our classifier (raw audio) |  | yes | yes | 0.84 [0.76, 0.90] | 0.86 [0.79, 0.92] | 17/21, 53/222 | 15/21, 38/222 |
| PANNs, no training (preprocessed audio) |  |  | no | 0.80 [0.72, 0.87] | 0.77 [0.63, 0.88] | 16/21, 50/222 | 10/21, 22/222 |
| PANNs + our classifier (preprocessed audio) |  |  | yes | 0.86 [0.79, 0.91] | 0.87 [0.79, 0.93] | 19/21, 46/222 | 12/21, 22/222 |
| Ensemble: spectral model and PANNs (preprocessed) |  |  | yes | 0.91 [0.87, 0.95] | 0.89 [0.83, 0.94] | 18/21, 46/222 | 17/21, 34/222 |

| Check | AUC, bus vs car | Buses |
| --- | --- | --- |
| Test set (all buses and cars) | 0.86 [0.80, 0.93] | 21 |
| Both recordings, 10 time blocks | 0.89 [0.87, 0.92] | 72 |
| Train day 1 (24 Nov), test day 2 (1 Dec) | 0.90 [0.87, 0.93] | 52 |
| Train day 2 (1 Dec), test day 1 (24 Nov) | 0.82 [0.75, 0.89] | 20 |
| Test set, near lane | 0.83 [0.69, 0.95] | 13 |
| Test set, far lane | 0.84 [0.72, 0.92] | 8 |
| Test set, day 1 (24 Nov) | 0.73 [0.42, 0.94] | 5 |
| Test set, day 2 (1 Dec) | 0.90 [0.83, 0.95] | 16 |

![Figure 2. The spectral model under four checks.](fig_robustness.png)

Figure 2. The spectral model under four checks.

### 4.2 Who is the noise source? (step 3)

![Figure 3. Pass-by level on the test set of each day.](fig_resultB_testset.png)

Figure 3. Pass-by level on the test set of each day.

| Test set | Cars | Buses | Buses, % of vehicles | Bus minus car level, video labels (dB) | Buses louder than the median car | Called bus minus called car, microphone only (dB) | Near-lane share, cars / buses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| day 1 (24 Nov) | 79 | 5 | 6% | 9.0 [-1.6, 12.4] | 4 of 5 | 3.1 [-0.5, 6.9] | 24% / 60% |
| day 2 (1 Dec) | 143 | 16 | 10% | 7.3 [3.9, 9.9] | 16 of 16 | 6.8 [5.0, 9.0] | 14% / 62% |
| both days | 222 | 21 | 9% | 7.3 [4.4, 10.2] | 20 of 21 | 6.0 [3.8, 7.5] | 18% / 62% |

| All data | Buses | Cars | Bus minus car, median pass-by level (dB) | Buses louder than the median car |
| --- | --- | --- | --- | --- |
| Near lane | 41 | 183 | 6.5 [5.0, 8.5] | 90% |
| Far lane | 31 | 852 | 6.1 [4.2, 7.6] | 90% |
| Both lanes pooled | 72 | 1035 | 7.1 [6.1, 8.4] | 92% |
| day 1 (24 Nov) | 20 | 283 | 5.8 [2.0, 7.4] | 85% |
| day 2 (1 Dec) | 52 | 752 | 7.8 [6.7, 9.5] | 94% |

Level = loudest moment of the 50 to 8000 Hz band power in the 3 s around the pass. Values that pool both lanes are larger than the same-lane values because buses use the near lane more often. The share of total sound energy from buses is not reported: it is dominated by a few very loud passes and differs several-fold between the two test sets.

![Figure 4. Pass-by level by vehicle type and lane, all data.](fig_noise_by_lane.png)

Figure 4. Pass-by level by vehicle type and lane, all data.

![Figure 5. Spectrum shape of buses minus cars, loudness removed.](fig_spectrum_bus_vs_car.png)

Figure 5. Spectrum shape of buses minus cars, loudness removed.

### 4.3 Trucks (step 4)

| Method | AUC, truck vs car | Trucks above 90% of cars |
| --- | --- | --- |
| Spectral model, 10 time blocks | 0.54 [0.28, 0.81] | 1 of 6 |
| Spectral model, each truck left out in turn | 0.79 [0.59, 0.94] | 2 of 6 |
| Low-frequency minus tyre-band level, one feature, no training | 0.85 [0.70, 0.98] | 3 of 6 |
| PANNs 'Truck' output, no training (raw audio) | 0.70 [0.34, 0.94] | 3 of 6 |
| PANNs 'Truck' output, no training (preprocessed audio) | 0.73 [0.38, 0.99] | 3 of 6 |

Low-frequency minus tyre-band level: car median 4.0 dB, bus median 6.2 dB, trucks 18.9, 17.6, 16.1, 10.1, 8.6, 5.2 dB. The two validation schemes of the trained model disagree and all intervals are wide; the single feature was looked at after the trucks were known.

![Figure 6. Low-frequency minus tyre-band level.](fig_truck_low_frequency.png)

Figure 6. Low-frequency minus tyre-band level.

### 4.4 Public truck recordings, with a control (step 5)

| Setting | Part | Public trucks found | Field trucks found | Public cars called truck (control) | Field cars called truck | Buses called truck | AUC truck vs all others | AUC truck vs public cars (control) | AUC bus vs car |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mixed in, level matched to our cars | validation (training part) | 16 of 20 | 1 of 3 | 12 of 20 | 54 of 813 | 9 of 51 | 0.91 [0.83, 0.96] | 0.57 [0.39, 0.74] | 0.86 [0.81, 0.91] |
| mixed in, level matched to our cars | test set | 5 of 8 | 1 of 3 | 3 of 8 | 17 of 222 | 1 of 21 | 0.83 [0.67, 0.94] | 0.62 [0.33, 0.92] | 0.86 [0.80, 0.91] |
| mixed in, each clip lowered by a random 5-10 dB | validation (training part) | 9 of 20 | 1 of 3 | 12 of 20 | 94 of 813 | 10 of 51 | 0.80 [0.69, 0.88] | 0.42 [0.24, 0.60] | 0.87 [0.82, 0.92] |
| mixed in, each clip lowered by a random 5-10 dB | test set | 5 of 8 | 0 of 3 | 4 of 8 | 34 of 222 | 2 of 21 | 0.74 [0.61, 0.86] | 0.49 [0.18, 0.77] | 0.87 [0.81, 0.93] |
| clips alone, equalised to our cars | validation (training part) | 17 of 20 | 1 of 3 | 13 of 20 | 32 of 813 | 4 of 51 | 0.96 [0.94, 0.98] | 0.58 [0.40, 0.74] | 0.87 [0.82, 0.92] |
| clips alone, equalised to our cars | test set | 5 of 8 | 0 of 3 | 7 of 8 | 11 of 222 | 1 of 21 | 0.88 [0.77, 0.96] | 0.43 [0.15, 0.72] | 0.87 [0.81, 0.92] |

'Truck vs all others' looks good, but 'truck vs public cars' is near chance in every setting and many public cars are called truck: the class the model learned is 'clip from the public data set'. Bus vs car is unaffected. Listening examples: `step5_public_truck_clips/out/mixed_examples/`.

### 4.5 Counting (step 6)

| Check | Windows | Mean vehicles per window | r | Mean error (vehicles) | Mean error when guessing the mean |
| --- | --- | --- | --- | --- | --- |
| Both recordings, 10 time blocks | 217 | 5.1 | 0.62 | 2.16 | 2.98 |
| Train day 1 (24 Nov), test day 2 (1 Dec) | 158 | 5.1 | 0.60 | 2.14 | 2.93 |
| Train day 2 (1 Dec), test day 1 (24 Nov) | 59 | 5.1 | 0.63 | 2.19 | 2.92 |

| True vehicles in window | Windows | Mean true | Mean predicted |
| --- | --- | --- | --- |
| 0 to 2 | 59 | 1.1 | 3.0 |
| 3 to 5 | 63 | 3.9 | 5.0 |
| 6 to 8 | 59 | 7.0 | 6.1 |
| 9 or more | 36 | 10.8 | 7.5 |

![Figure 7. Vehicles per 30 s window, predicted against true.](fig_counting.png)

Figure 7. Vehicles per 30 s window, predicted against true.

### 4.6 Audio-only streaming, preliminary (step 7)

| Alarm level (percentile of training scores) | Training audio: F1 of alarms | Test audio: buses with an alarm while in view | Alarms | Alarms with no bus in view | False alarms per minute |
| --- | --- | --- | --- | --- | --- |
| 85 | 0.41 | 20 of 21 | 91 | 58 | 1.97 |
| 90 | 0.50 | 19 of 21 | 62 | 38 | 1.29 |
| 93 | 0.53 | 18 of 21 | 42 | 23 | 0.78 |
| 95 | 0.54 | 16 of 21 | 38 | 21 | 0.71 |
| 97 | 0.55 | 12 of 21 | 27 | 15 | 0.51 |

More buses are found at a lower alarm level, at the price of more false alarms. The F1 on the training audio is nearly flat across these levels, so the whole table is the result. At the level with the best training F1, under three scoring rules:

| Scoring rule | Buses with an alarm | Alarms | Alarms with a bus | Alarms without a bus | False alarms per minute |
| --- | --- | --- | --- | --- | --- |
| Line crossing: alarm within 2 s of the bus crossing the count line | 4 of 21 | 27 | 4 | 23 | 0.78 |
| In view: alarm while the camera tracks the bus (2 s margin) | 12 of 21 | 27 | 12 | 15 | 0.51 |
| In view, plus hand-checked alarms where the video shows a bus the camera did not log then | 12 of 21 | 27 | 14 | 13 | 0.44 |

Per vehicle without exact alignment (best window within 1.5 s of the crossing): AUC 0.85 [0.78, 0.92]. The line-crossing rule is too strict at this site: buses wait at a traffic light and stay audible long before they cross. The test audio was examined several times while this step was developed.

| id | session | local_time | seen_in_video | bus_present |
| --- | --- | --- | --- | --- |
| 1 | field1 | 16:34:53 | many cars waiting at the traffic light (not moving so not logged) | no |
| 2 | field1 | 16:35:58 | no vehicle nearby | no |
| 3 | field2 | 17:39:20 | near lane waiting at the traffic light (not moving so not logged) | no |
| 4 | field2 | 17:42:43 | a car | no |
| 5 | field2 | 17:50:48 | a bus waiting at the traffic light on the right (did not cross the line) | yes |
| 6 | field2 | 17:50:54 | the same bus still waiting (continuation of 5) | yes |
| 7 | field2 | 17:53:37 | a bus passes | yes |
| 8 | field2 | 17:55:44 | no vehicle in view but other vehicles can be heard | no |
| 9 | field2 | 17:58:28 | a bus and a car | yes |
| 10 | field2 | 17:58:54 | a car in the near lane; far lane waiting at the light with cars and buses | yes |
| 11 | field2 | 17:59:11 | continuation of 10 | yes |
| 12 | field2 | 17:59:55 | a bus stopped on the count line with another bus behind it | yes |

![Figure 8. Bus score from the microphone over a 75 s stretch of the day-2 test set, at the strictest alarm level of the table.](fig_streaming_example.png)

Figure 8. Bus score from the microphone over a 75 s stretch of the day-2 test set, at the strictest alarm level of the table.

## 5. Limits

- One site and one microphone position; two evenings.
- 6 trucks, none with three or more axles; no truck detector is claimed.
- Levels are relative (uncalibrated microphone).
- Camera labels mark line crossings: vehicles idling at the traffic light are audible but unlabelled, and some vehicles are missed after dark.
- Counting underestimates busy periods.

## 6. How to reproduce

`python run_all.py` in `analysis_v2` runs steps 1 to 7 and this report. Tables and figures of each step are in `stepN_*/out/`; the protocol is at the top of `common.py`.
