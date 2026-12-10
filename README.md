# Rock Paper Scissors AI | Real-Time Gesture Recognition

A computer vision game that classifies webcam hand gestures using a CNN and plays against a randomized computer opponent.

**Stack:** Python · TensorFlow · Keras · OpenCV · NumPy

## Architecture

```mermaid
flowchart LR
 A[Webcam] --> B[Center ROI]
 B --> C[Resize and normalize]
 C --> D[CNN inference]
 D --> E[Gesture and confidence]
 E --> F[Game logic and scoreboard]
```

## Features

- Real-time classification of rock, paper and scissors.
- Central region of interest with 128 × 128 image preprocessing.
- Countdown, round results and live scoreboard.
- On-screen prediction confidence.

## Getting started

```bash
git clone https://github.com/Mohamedkh1231/Rock-Paper-Scissors.git
cd Rock-Paper-Scissors
python -m pip install opencv-python tensorflow numpy
```

The application expects `rock_paper_scissors_cnn.keras` in the project directory. The model file is not currently included in the repository. Use the included training notebook to prepare the model before running:

```bash
python APP.py
```

Press Space to start a round and Q to quit. A working webcam is required.

## Repository structure

| File | Purpose |
|---|---|
| `APP.py` | Live inference and game logic |
| `Rock_Paper_Scissors_Real_Time_Gesture_Recognition.ipynb` | Model development notebook |

## Limitations

Predictions depend on lighting, camera placement and gesture visibility. The computer opponent selects moves randomly; the CNN recognizes the player's gesture rather than learning game strategy.

---

[Author: Mohamed Khaled](https://github.com/Mohamedkh1231)
