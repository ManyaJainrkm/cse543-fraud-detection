# CSE 535 Project 1: Context Monitoring App

**Name:** Manya Jain
**ASU ID:** 1236967084

## How the app works

The app has three screens and a local Room (SQLite) database.

- **Activity 0 (MainActivity):** the start screen. "Record health data" opens Activity 1. "Delete all recorded data" erases every row in the database.
- **Activity 1 (SignsActivity):** measures two vital signs.
  - Heart rate: the helper function reads frames from a 45 second back camera video (flash on, finger over the lens) and counts brightness peaks in the red coloration. Because I developed on an emulator, the app uses the course provided heart rate video file.
  - Respiratory rate: the helper function uses 45 seconds of X, Y and Z accelerometer data from a phone resting on the chest. On the emulator, the app reads the three course provided CSV files.
- **Activity 2 (SymptomsActivity):** the user picks a symptom from a list of 10 and rates it from 0 to 5. Any symptom not rated is saved as 0. "Upload Symptoms" inserts one row containing 12 values (heart rate, respiratory rate and 10 symptom ratings) plus a timestamp.

---

## Q1. Specifications to provide to Health-Dev

Health-Dev takes a high level model of the system written in AADL and generates both the sensor code and the smartphone code from its codebase. As someone new to programming, my job would be to describe *what* the system must do precisely enough for the parser and code generator to work. I would provide the specification in the three parts the Health-Dev specification module expects, plus the requirements the model should be verified against.

**1. Sensor specification (one per sensed signal)**

*Heart rate sensor*
- Sensor properties: sensor type is photoplethysmography (PPG), using the back camera as the sensor and the flash as the light source. Sampling frequency is the video frame rate (for example 30 frames per second), the recording duration is 45 seconds, and the platform is the smartphone camera.
- Algorithm subcomponents as an execution sequence: raw frames, then average red intensity over a region of the frame, then a moving average to smooth the signal, then PeakDetect, then HRcal (heart rate in beats per minute). The Health-Dev codebase already includes peak detection and a PPG pulse width calculator, so most of this chain can be matched by name.
- Output port: heart rate value.

*Respiratory rate sensor*
- Sensor properties: sensor type is a 3 axis accelerometer, with a sampling frequency, 45 second duration, and a required context: the user lies down with the phone on their chest.
- Algorithm subcomponents: X, Y and Z samples, then magnitude, then change detection against a threshold, then a breaths per minute calculator.
- Output port: respiratory rate value.

Written in the style of Figure 3 of the paper, the heart rate sensor would look roughly like this:

```
system implementation Sensor.HeartRate
  subcomponents
    Algorithm_Mean: process Algorithm.Mean_1;
    Algorithm_Peak: process Algorithm.PeakDetect_1;
    Algorithm_HR:   process Algorithm.HRcal_1;
  connections
    AlgIn:   data port InputData -> Algorithm_Mean.Input;
    AlgOut1: data port Algorithm_Mean.Output -> Algorithm_Peak.Input;
    AlgOut2: data port Algorithm_Peak.Output -> Algorithm_HR.Input;
    AlgOut3: data port Algorithm_HR.Output -> OutputData;
  properties
    SensorParameter::SamplingFrequency => 30 Hz;
    SensorParameter::SensorType => "PPG";
    SensorParameter::Platform => smartphone_camera;
end Sensor.HeartRate;
```

Two gaps would affect me as a beginner. First, a respiratory rate algorithm based on the accelerometer is not in the Health-Dev codebase, and the paper states there is no easy way to specify algorithms outside the codebase, so I would need to supply that function myself. Second, the smartphone side currently supports only algorithms with one input. The respiratory calculation needs three axes, so I would specify the magnitude computation first on the sensor side, where multiple inputs are allowed, so the phone receives a single stream.

**2. Network specification**

In Project 1 both sensors are built into the phone, so the phone acts as both the sensor platform and the base station and there is no radio link to specify. If I replaced the camera with an external sensor such as a Shimmer ECG chest strap, I would specify Bluetooth communication, node IDs, single hop routing to the phone, and a radio schedule (always on, on only during transmission, or duty cycled), together with the packet error rate the system can tolerate.

**3. Smartphone specification**

- Buttons and their OnClick actions: Measure Heart Rate and Measure Respiratory Rate (start sensing commands), Symptoms, Upload Symptoms, and Delete All Data.
- Text views: the computed heart rate and respiratory rate.
- Graph: the raw red intensity or accelerometer magnitude, so the user can see that the measurement is working.
- Algorithm input map: sensor outputs go to local storage.
- Symptom input: 10 symptoms, each rated 0 to 5. Health-Dev's UI codebase covers buttons, text views, graphs and a drop down for sampling frequency, but not a symptom list with a star rating, so I would expect to add that screen by hand after generating the code.

**4. Requirements to verify before generating code**

Health-Dev is meant to take a *requirements verified* model, so I would state:
- An energy budget, since 45 seconds of camera and flash is expensive.
- A maximum processing delay, since heart rate processing can take 3 to 4 minutes.
- Where processing should run (on the phone or offloaded).
- A privacy requirement that all stored data can be deleted.

The main lesson for a beginner is that the generated code can only be as good as the specification: the sensing properties, the order of the algorithms, and the requirements all have to be spelled out.

---

## Q2. Using bHealthy to give feedback and build a model of the user

Right now my Project 1 app is a data logger. It measures, stores a row, and gives the user nothing back. bHealthy shows how to close that loop with five components: sensors, assessment, activity suggestion, training applications, and a wellness report. Here is how I would apply each one to the data my app already stores.

**Giving feedback to the user**

1. **Assessment.** Every Upload Symptoms creates a row with heart rate, respiratory rate, 10 symptom ratings and a timestamp. After several sessions, the app can compute a personal baseline (for example the median resting heart rate and respiratory rate). Each new session is compared against that baseline, the same way bHealthy compares a baseline heart rate with the heart rate after exercise to decide whether to recommend PETPeeves.
2. **Activity suggestion.** Rules map combinations of readings to suggestions. A respiratory rate above baseline together with high "Shortness of Breath" or "Feeling Tired" ratings could suggest a guided breathing session. An elevated resting heart rate with a headache could suggest resting and measuring again later. High fever ratings should direct the user to a medical professional, because this is a wellness tool, not a diagnostic one.
3. **Training with physiological feedback.** BrainHealth drives a particle display with a single ratio computed from the signal. I would apply the same idea to breathing: the accelerometer measures breathing rate live, and the particles gather toward the center as the user slows toward a target pace. A PETPeeves style virtual pet whose mood depends on regular logging would encourage consistent use.
4. **Wellness report.** Like bHealthy's report generator, the app would score the week from 1 to 10 by combining logging consistency, total symptom burden (the sum of ratings), and how the vital signs compare with baseline.

**A novel application: a context-aware symptom and vitals coach**

The weakness in Project 1 is that every reading is stored as if it were equally trustworthy. The helper algorithms use fixed thresholds (a difference of 3500 for heart rate peaks, 0.15 for respiratory changes), so the same person can produce different numbers depending on how and when they measure. My application would improve context sensing in three ways:

- **Record context with every measurement.** This includes whether the user was still in the seconds before measuring (accelerometer variance), the time of day, whether the finger fully covered the lens (red channel level and variation), and whether the phone moved during the respiratory reading. Readings taken in poor conditions are flagged instead of treated as truth.
- **Personalize thresholds.** The Health-Dev paper lists adaptive thresholding as something it cannot yet do. The user model can supply per user thresholds learned from that person's own clean readings.
- **Prompt at the right time.** When symptoms are reported, the app asks the user to measure again under good conditions (lying still, resting).

**Generating the model of the user**

The user model would contain:
- Baseline ranges for heart rate and respiratory rate in each context (for example resting in the morning versus resting in the evening).
- Which symptoms occur together, and how they relate to the vital signs (for example, whether this user's "Feeling Tired" ratings rise when respiratory rate rises).
- How the user responds to training, such as whether respiratory rate drops after a breathing session. This mirrors how bHealthy's training apps record their own effectiveness.

The model feeds back into the system through better thresholds, better suggestions and better timing, and each new session updates it. The structure follows bHealthy's shared physiological database: the Project 1 table is the shared data, each training feature adds its own table, and the report generator queries all of them. The delete button must also clear the model, because it is derived from personal health data.

---

## Q3. Is mobile computing mostly about app development?

My view has changed. Before this project I thought of mobile computing as building screens. In my app, the user interface was the smallest and easiest part: three screens and a few buttons. The difficult parts were somewhere else.

**Sensing is signal processing under imperfect conditions.** Heart rate does not come from a heart rate sensor. It comes from treating the camera as a PPG sensor and tracking changes in red intensity across video frames. The result depends on finger pressure, lighting and movement, and the helper code relies on fixed thresholds that will not suit every user or phone.

**Resources are limited.** Heart rate processing decodes video frames and can take several minutes. I had to run it on a background thread so the screen would not freeze. Recording 45 seconds with the camera and flash on also costs a lot of battery. The Health-Dev paper treats energy as a requirement to verify before any code is written: its sensor had to run at a radio duty cycle of 8.2% to survive on energy scavenged from body heat.

**Context changes what the data means.** The respiratory reading is only valid when the user is lying down with the phone on their chest; the same accelerometer values mean something different while walking. Health-Dev's second case study shows the same problem at the network level, where user movement changes wireless link quality and the system has to adjust transmission power to keep packet errors within limits.

**Developing without the real device.** I built the app on an emulator that has no real camera or accelerometer input, so I had to replay recorded CSV files and a recorded video. Testing a mobile system means testing the sensing and data pipeline, not just whether the buttons work.

**Data and privacy are part of the design.** The "delete all recorded data" requirement exists because of data protection laws and app store rules, not because of the interface.

**It is a distributed system.** bHealthy spans an EEG headset, ECG sensors, a laptop and a phone, and Health-Dev generates code for both the sensors and the phone. Deciding where each computation runs is a core design question.

So I now see mobile computing as building systems that sense the user and their environment through small, battery powered, moving hardware, process that data efficiently and reliably, and return useful feedback. App development is the layer the user sees on top of that system.

---

## Generative AI Acknowledgment

Portions of the code in this project were generated with assistance from Claude, an AI tool developed by Anthropic. Claude was also used to help outline and draft the written answers above, which I reviewed and edited.

Reference: Anthropic. (2026). Claude [Large language model]. claude.ai

* Estimated percentage of code influenced by Generative AI: XX%
* Method: lines generated with AI divided by lines I added, excluding the template code Android Studio generated when the project was created. Adjusted for lines I rewrote myself.

Each AI assisted section of code has an inline comment block listing the tool, date, purpose and prompt.

## Links

- Demo video (unlisted YouTube): https://youtu.be/k6pIGxa_nYk
