# Unity Basketball App

This project is a Unity-based basketball training app connected with a Python backend.
The Python side handles the camera/video input, court calibration, player detection, and sends data to UI.
The Unity side displays the game scene, player position, score, shot result, leaderboard, and statistics.

---

## 1. Project Setup

### Step 1: Open Anaconda Prompt or Terminal

Open Anaconda Prompt or terminal on your computer.

### Step 2: Go to the Project Folder


## 2. Create Conda Environment

The conda environment is created from the `basketball.yml` file.

Run:

```bash
conda env create -f basketball.yml
```

This installs the required Python version and packages for the project.

---

## 3. Activate Conda Environment

After the environment is created, activate it:

```bash
conda activate basketball
```

If the environment name inside `basketball.yml` is different, use that environment name instead.

To check available conda environments, run:

```bash
conda env list
```

---

## 4. Run `main.py`
---

## 5. Select Video Input Mode

The project can run with three types of video input:

1. Webcam
2. Saved video
3. GoPro or external camera

---

## 6. Mode 1: Webcam

Use this mode for the built-in laptop webcam.

---

## 7. Mode 2: Saved Video

Use this mode when running the app with a recorded basketball video.

---

## 8. Mode 3: GoPro or External Camera

Use this mode when using a GoPro or another external camera.

Connect the camera to the computer first.

If the screen is black, change the camera index and run the program again.

---

## 9. Court Calibration

Determine whether recalibration is needed.

### Select Four Court Points

When the video frame appears, click the four court points in this order:

```text
bottom-left → bottom-right → top-right → top-left
```

The order is very important.



## 10. Run the UI

After `main.py` is running:

1. activate another env and cd to the folder 'ty-leopards-main'
2. run python main.py
3. activate another env and cd to the folder 'basketball system'
4. run python -m display 



