"""Report - collects the outputs of steps 1-7 into three documents (each as .html with the figures inside, and as .md):
  REPORT_full   the complete analysis, section by section
  POSTER_data   the text, numbers and the two figures for each box of the poster
  EVIDENCE      likely questions, each with the table or figure that answers it
All figures are also copied to report/out/."""
import shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import common as C

OUT = C.out_dir("report")
STEPS = ["step1_data_labels", "step2_bus_vs_car", "step3_noise_source", "step4_trucks", "step5_public_truck_clips", "step6_counting", "step7_streaming"]
for s in STEPS:
    for f in (C.ROOT / s / "out").glob("fig_*.png"):
        shutil.copy(f, OUT / f.name)
m1, m2, m3, m4, m5, m6, m7 = [C.load_json(s) for s in STEPS]
if not all([m1, m2, m3, m4, m6]):
    raise SystemExit("run steps 1-4 and 6 first (python run_all.py)")
T = lambda step, name: C.load_csv(step, name)
has5, has7 = bool(m5) and "skipped" not in m5, bool(m7)
SP, PN, PC = "Spectral model (48 bands + 4 level features)", "PANNs, no training (raw audio)", "PANNs + our classifier (raw audio)"
auc = lambda n, k="test": C.fmt(m2[k][n]) if n in m2[k] else "n/a"
a0 = lambda n: f"{m2['test'][n][0]:.2f}" if n in m2["test"] else "n/a"
d1, d2 = C.DAY["field1"], C.DAY["field2"]
sp1, sp2 = m1["split"][d1], m1["split"][d2]
truck_sentence = (f"Only {m4['n']} trucks in {m1['minutes']} min; not detectable yet (trained model AUC {C.fmt(m4['auc']['blocks'])} with time blocks, "
                  f"{C.fmt(m4['auc']['loo'])} with each truck left out).")
public_sentence = ("Public truck recordings mixed into our audio did not help: equally processed public car clips were called truck about as often "
                   f"({m5['test']['mix']['Public cars called truck (control)']} against {m5['test']['mix']['Public trucks found']} trucks; "
                   f"truck vs public cars AUC {m5['test']['mix']['AUC truck vs public cars (control)']}).") if has5 else ""
stream_sentence = (f"Audio-only streaming without the camera, preliminary: depending on the alarm level, {m7['found_range']} buses raised an alarm while in view, "
                   f"with {m7['fa_range']} false alarms per minute.") if has7 else ""

# =============================================================== POSTER_data
P = C.Report(OUT)
P.p("Every number below comes from the step outputs of this run. Text in bullets can be pasted into the poster as it stands.")
P.h("Top numbers")
P.table(pd.DataFrame([{"Number": f"{m1['vehicles']:,}", "Caption": "vehicles labelled, two sessions"},
                      {"Number": f"AUC {a0(SP)}", "Caption": "bus vs car from audio alone, on the test set"},
                      {"Number": f"+{float(m3['near'].split(' ')[0]):.0f} dB", "Caption": "a bus against a car in the same lane"}]))
P.h("Data: label review")
P.bullets([f"Two sessions, {m1['minutes']} min: {m1['cars']:,} cars, {m1['buses']} buses, {m1['trucks']} trucks",
           f"Camera labels audited against video: {m1['wrong_class']} buses or trucks stored as \"car\", {m1['buses_not_logged']} buses not logged at all",
           "SUVs, pickups and vans counted as car; shuttles as bus",
           "Optional: the camera stores the majority class over the whole track, so a bus first seen far away is logged as a car"])
P.h("Data: chronological split (two bars)")
P.table(T("step1_data_labels", "split.csv"))
P.p(f"Bar text: Day 1 - model fitting: first {sp1['Training minutes']} min, test: last {sp1['Test minutes']} min. "
    f"Day 2 - model fitting: first {sp2['Training minutes']} min, test: last {sp2['Test minutes']} min.")
P.h("Modeling: table")
P.table(pd.DataFrame([{"Task": "Bus vs car", "Method": "Spectral model", "Pipeline": "48 frequency bands + 4 level features -> logistic regression"},
                      {"Task": "", "Method": "PANNs, no training", "Pipeline": "pretrained \"Bus\" score, no site training"},
                      {"Task": "", "Method": "PANNs + classifier", "Pipeline": "embeddings -> logistic regression on our labels"},
                      {"Task": "Noise by vehicle type", "Method": "Pass-by level", "Pipeline": "loudest moment of each pass -> compare buses with cars"}]))
P.p("Note under the table: PANNs: audio network pretrained on AudioSet. All models use 3 s of raw audio around each pass. "
    "Trained on the first part of both recordings; tested once on the last part.")
P.h("Result A - Vehicle classification (bus vs car)")
P.fig("fig_resultA_methods.png", "Poster figure A. Points: AUC; bars: 95% bootstrap intervals; all methods on the same test set. AUC: 0.5 = chance, 1.0 = perfect.")
P.bullets([f"Spectral model: {m2['found']} of {m2['n_test_bus']} buses found; {m2['flagged']} of {m2['n_test_car']} cars flagged",
           f"Simple spectral model matches the pretrained network (PANNs + classifier {a0(PC)})",
           f"Train on one day, test on the other: {m2['cross_12'][0]:.2f} and {m2['cross_21'][0]:.2f}"])
P.h("Result B - Who is the noise source?")
P.fig("fig_resultB_testset.png", "Poster figure B. Pass-by level on the test set of each day, relative to the median car of that day; each bus is one point.")
P.bullets([f"{m3['louder']} buses are louder than the median car",
           f"Median bus is {m3['day_db'][d1]:.0f} dB (day 1, n = {m3['n_bus_by_day'][d1]}) and {m3['day_db'][d2]:.0f} dB (day 2) louder than the median car",
           f"Same lane, all data: +{float(m3['near'].split(' ')[0]):.1f} dB (near lane), +{float(m3['far'].split(' ')[0]):.1f} dB (far lane)"])
P.h("Conclusion (wording changes)")
P.bullets(["\"how much traffic passes, which vehicle types, and how loud each one is\" -> \"which vehicle types pass, and how much louder each type is than a car\"",
           "Remove \"truck routes\" from the list of actions", "Flow step 2: \"Count & classify\" -> \"Classify & measure\""])
P.h("Limitations and next steps")
P.bullets([x for x in ["One site, two evenings; microphone not calibrated, so levels are relative",
                       "Trucks: " + truck_sentence + (" " + public_sentence if public_sentence else ""),
                       f"Counting vehicles from audio follows the trend only (r = {m6['r']} per 30 s); vehicles idling at the traffic light are audible but not labelled",
                       "Next: record at delivery hours for trucks. " + stream_sentence] if x])
P.save("POSTER_data", "Poster data sheet: text, numbers and figures for each box")

# =============================================================== EVIDENCE
E = C.Report(OUT)
E.p("One block per likely question. Each has a one-sentence answer and the table or figure behind it.")
E.h("1. How do you know the labels are right?")
E.p(f"Camera labels were checked against video: {m1['wrong_class']} buses or trucks had been stored as car and {m1['buses_not_logged']} buses were not logged at all. "
    f"Of {m1['camera_truck_total']} events the camera called truck, only {m1['camera_truck_true']} were trucks.")
E.table(T("step1_data_labels", "label_audit.csv"))
E.h("2. Did you pick the best model on the test set?")
E.p(f"No. The model was chosen by time-block validation inside the training part ({m2['chosen']}); the test set was scored once per model.")
E.table(T("step2_bus_vs_car", "methods.csv"))
E.h("3. Does it hold on another day or in the other lane?")
E.p(f"Trained on one day and tested on the other: {C.fmt(m2['cross_12'])} and {C.fmt(m2['cross_21'])}. Near and far lane on the test set: {m2['near'][0]:.2f} and {m2['far'][0]:.2f}.")
E.table(T("step2_bus_vs_car", "robustness.csv"))
E.fig("fig_robustness.png", "The spectral model under four checks, with 95% intervals.")
E.h("4. Is the model only hearing loudness?")
E.p(f"No. Spectrum shape alone, with loudness removed, reaches {auc('Spectrum shape only (48 bands)')}; the four level features alone reach {auc('Level only (4 features)')}.")
E.fig("fig_spectrum_bus_vs_car.png", "Average spectrum shape of buses minus that of cars, loudness removed: less in the tyre-noise range (about 700 to 2500 Hz), more below about 450 Hz and above about 4.5 kHz.")
E.h("5. Is the bus really louder, or is it just closer?")
E.p(f"In the same lane a bus is {m3['near']} dB (near) and {m3['far']} dB (far) louder. The pooled value ({m3['pooled']} dB) is larger because buses use the near lane more often.")
E.table(T("step3_noise_source", "same_lane.csv"))
E.fig("fig_noise_by_lane.png", "Pass-by level by vehicle type and lane, all data.")
E.h("6. Can you say that without the camera labels?")
E.p(f"On the test set, vehicles the microphone model calls bus are {m3['mic_only']} dB louder than those it calls car. The model uses level, so this is partly circular; it shows the two results are consistent.")
E.table(T("step3_noise_source", "test_set_by_day.csv"))
E.h("7. Why is counting weak?")
E.p(f"r = {m6['r']} per 30 s over {m6['windows']} windows, mean error {m6['mae']} vehicles against {m6['mae_mean']} for guessing the mean. Passes overlap, and vehicles waiting at the traffic light are audible but have no label.")
E.table(T("step6_counting", "counting_by_volume.csv"))
E.fig("fig_counting.png", "Predicted against true vehicles per 30 s window.")
E.h("8. Why no truck class?")
E.p(truck_sentence + f" {m4['lf_above_car_median']} of {m4['n']} trucks have more low-frequency engine sound than the median car, but the same feature rises for slow cars "
    f"({m4['lf_slow_cars']:.1f} dB below 10 km/h against {m4['lf_fast_cars']:.1f} dB at 35 km/h or more).")
E.table(T("step4_trucks", "trucks.csv"))
E.fig("fig_truck_low_frequency.png", "Low-frequency minus tyre-band level; each truck is one point.")
if has5:
    E.h("9. Why not borrow truck recordings from a public data set?")
    E.p("Tried with IDMT-Traffic, three ways. In every setting the control fails: public car clips, processed the same way, are called truck about as often as public truck clips. The model learns the recording source, not the truck.")
    E.table(T("step5_public_truck_clips", "public_truck_clips.csv"))
    E.p("Test-set confusion matrix, clips mixed in at matched level:")
    E.table(T("step5_public_truck_clips", "confusion_mix.csv"))
if has7:
    E.h("10. Does it work without the camera at run time?")
    E.p(f"Preliminary. Sliding the same model through {m7['minutes']:.0f} min of test audio: depending on the alarm level, {m7['found_range']} buses raise an alarm while in view, with {m7['fa_range']} false alarms per minute. "
        f"Scored per vehicle without exact alignment the AUC is {C.fmt(m7['per_vehicle_auc'])}. Of {m7['reviewed_total']} alarms with no camera event that were checked on video, {m7['reviewed_bus']} had a bus present (waiting at the light, or not tracked after dark). "
        "The test audio was looked at several times while this was developed, so these are not clean test numbers.")
    E.table(T("step7_streaming", "operating_points.csv"))
    E.p("The same alarms under three scoring rules, at the level with the best training F1 (the F1 is nearly flat across levels, so no single level is singled out as the result):")
    E.table(T("step7_streaming", "streaming.csv"))
    E.table(T("step7_streaming", "alarm_review.csv"))
    E.fig("fig_streaming_example.png", "A 75 s stretch of the day-2 test set at the strictest alarm level of the table: bus score from the microphone, the alarm it raises, and the buses seen in the video. The first bus stays below this level and is found at the lower levels.")
E.save("EVIDENCE", "Evidence summary: questions and the results that answer them")

# =============================================================== REPORT_full
R = C.Report(OUT)
R.h("1. Summary")
R.bullets([x for x in [
    f"**Data.** Two evening recordings at one kerb, {m1['minutes']} minutes: {m1['cars']:,} cars, {m1['buses']} buses, {m1['trucks']} trucks. The camera gives the label and the time of each pass; every model uses audio only.",
    f"**A microphone alone tells buses from cars.** On the test set ({m2['n_test_bus']} buses, {m2['n_test_car']} cars): AUC {auc(SP)}; {m2['found']} buses found with {m2['flagged']} cars flagged. Trained on one day and tested on the other: {C.fmt(m2['cross_12'])} and {C.fmt(m2['cross_21'])}.",
    f"**Buses are the louder source per pass.** Buses are {m3['bus_share']} of vehicles. In the same lane a bus is {m3['near']} dB (near) and {m3['far']} dB (far) louder than a car. On the test set {m3['louder']} buses are louder than the median car.",
    f"**Counting follows the trend only.** r = {m6['r']} per 30 s, mean error {m6['mae']} vehicles against {m6['mae_mean']} for guessing the mean.",
    "**Trucks are not separable yet.** " + truck_sentence, public_sentence and "**Public truck recordings do not fill the gap.** " + public_sentence,
    stream_sentence and "**Without the camera at run time.** " + stream_sentence] if x])
R.h("2. Sensors and data")
R.p("Camera node: Intel D455 with YOLO11n and ByteTrack on a Jetson Orin; it logs one event per tracked vehicle (class, lane, speed, time it crosses the count line). "
    "Microphone node: INMP441 MEMS microphone on an ESP32, 16 kHz. The microphone is not calibrated: differences between vehicles are meaningful, absolute decibels are not.")
R.table(T("step1_data_labels", "data.csv"))
R.table(T("step1_data_labels", "split.csv"))
R.p("Test set: the last 8 minutes of day 1 and the last fifth of the events of day 2. Cars include SUVs, pickups and vans; buses include shuttles; bicycles, motorcycles and one advertising truck are left out.")
R.h("2.1 Label audit against video", 3)
R.p("The camera stores the majority class over the whole track, so a bus first seen far away can be stored as a car, and after dark some buses are not tracked at all.")
R.table(T("step1_data_labels", "label_audit.csv"))
R.h("3. Models")
R.bullets(["**Input.** 3 s of raw audio around the time the vehicle crosses the count line.",
           "**Spectral model.** 48 mel-band spectrum-shape values (50 to 8000 Hz, loudest 0.3 s, mean over bands removed) and 4 level values; standardise, 16 principal components, logistic regression (C = 0.05, classes weighted equally).",
           "**PANNs.** CNN14 pretrained on AudioSet: its 'Bus' output with no training, and its 2048-value embedding with the same classifier.",
           "**Protocol.** Models are compared by time-block validation inside the training part; the test set is scored once per model."])
R.h("4. Results")
R.h("4.1 Bus vs car (step 2)", 3)
R.fig("fig_resultA_methods.png", "Figure 1. Bus vs car on the test set, three methods.")
R.table(T("step2_bus_vs_car", "methods.csv"))
R.table(T("step2_bus_vs_car", "robustness.csv"))
R.fig("fig_robustness.png", "Figure 2. The spectral model under four checks.")
R.h("4.2 Who is the noise source? (step 3)", 3)
R.fig("fig_resultB_testset.png", "Figure 3. Pass-by level on the test set of each day.")
R.table(T("step3_noise_source", "test_set_by_day.csv"))
R.table(T("step3_noise_source", "same_lane.csv"))
R.p("Level = loudest moment of the 50 to 8000 Hz band power in the 3 s around the pass. Values that pool both lanes are larger than the same-lane values because buses use the near lane more often. "
    "The share of total sound energy from buses is not reported: it is dominated by a few very loud passes and differs several-fold between the two test sets.")
R.fig("fig_noise_by_lane.png", "Figure 4. Pass-by level by vehicle type and lane, all data.")
R.fig("fig_spectrum_bus_vs_car.png", "Figure 5. Spectrum shape of buses minus cars, loudness removed.")
R.h("4.3 Trucks (step 4)", 3)
R.table(T("step4_trucks", "trucks.csv"))
R.p(f"Low-frequency minus tyre-band level: car median {m4['lf_car']:.1f} dB, bus median {m4['lf_bus']:.1f} dB, trucks {', '.join(f'{v:.1f}' for v in m4['lf_trucks'])} dB. "
    "The two validation schemes of the trained model disagree and all intervals are wide; the single feature was looked at after the trucks were known.")
R.fig("fig_truck_low_frequency.png", "Figure 6. Low-frequency minus tyre-band level.")
if has5:
    R.h("4.4 Public truck recordings, with a control (step 5)", 3)
    R.table(T("step5_public_truck_clips", "public_truck_clips.csv"))
    R.p("'Truck vs all others' looks good, but 'truck vs public cars' is near chance in every setting and many public cars are called truck: the class the model learned is 'clip from the public data set'. Bus vs car is unaffected. Listening examples: `step5_public_truck_clips/out/mixed_examples/`.")
R.h("4.5 Counting (step 6)", 3)
R.table(T("step6_counting", "counting.csv"))
R.table(T("step6_counting", "counting_by_volume.csv"))
R.fig("fig_counting.png", "Figure 7. Vehicles per 30 s window, predicted against true.")
if has7:
    R.h("4.6 Audio-only streaming, preliminary (step 7)", 3)
    R.table(T("step7_streaming", "operating_points.csv"))
    R.p("More buses are found at a lower alarm level, at the price of more false alarms. The F1 on the training audio is nearly flat across these levels, so the whole table is the result. At the level with the best training F1, under three scoring rules:")
    R.table(T("step7_streaming", "streaming.csv"))
    R.p(f"Per vehicle without exact alignment (best window within 1.5 s of the crossing): AUC {C.fmt(m7['per_vehicle_auc'])}. "
        "The line-crossing rule is too strict at this site: buses wait at a traffic light and stay audible long before they cross. The test audio was examined several times while this step was developed.")
    R.table(T("step7_streaming", "alarm_review.csv"))
    R.fig("fig_streaming_example.png", "Figure 8. Bus score from the microphone over a 75 s stretch of the day-2 test set, at the strictest alarm level of the table.")
R.h("5. Limits")
R.bullets(["One site and one microphone position; two evenings.", f"{m1['trucks']} trucks, none with three or more axles; no truck detector is claimed.",
           "Levels are relative (uncalibrated microphone).", "Camera labels mark line crossings: vehicles idling at the traffic light are audible but unlabelled, and some vehicles are missed after dark.",
           "Counting underestimates busy periods."])
R.h("6. How to reproduce")
R.p("`python run_all.py` in `analysis_v2` runs steps 1 to 7 and this report. Tables and figures of each step are in `stepN_*/out/`; the protocol is at the top of `common.py`.")
R.save("REPORT_full", "Vehicle-level traffic noise monitoring: complete analysis of both recordings")
print("written:", ", ".join(sorted(f.name for f in OUT.glob("*.html"))), "in", OUT)
