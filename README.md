<h1 align="center">⚡ PowerVerse</h1>
<h3 align="center">AI Hand Gesture System</h3>
<p align="center"><i>Two hands. Twelve superpowers. One webcam.</i></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/MediaPipe-Hand%20Tracking-009688?style=flat-square" alt="MediaPipe">
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy">
</p>

<p align="center"><a href="#installation">Installation</a> · <a href="#gesture-guide">Gesture Guide</a> · <a href="#keyboard-controls">Controls</a></p>

## 🚀 About the Project

PowerVerse is a Python-based computer vision project that turns simple hand movements into interactive superhero-style visual effects. Using a webcam, it tracks your hands and brings 12 different superpowers to life in real time.

## 🎬 Project Demo

<p align="center"><img src="preview.gif" alt="PowerVerse animated effects demonstration" width="800"></p>

## ✨ Features

- Real-time hand gesture recognition
- 12 interactive visual effects
- One-hand and two-hand gestures
- Camera-free demo mode
- Built-in video recording
- Eco mode for smoother performance on laptops

## 🛠️ Technologies

Python · OpenCV · MediaPipe · NumPy

## 🧠 How It Works

```mermaid
flowchart LR
    A[Webcam] --> B[Hand Tracking]
    B --> C[Gesture Recognition]
    C --> D[Visual Effects]
```

<a id="installation"></a>
## ⚙️ Installation

### 🚀 Quick Start (Windows)

Getting started with PowerVerse is simple.
You can run the project without typing any commands.

**Requirements**
- Windows 10 or 11
- Python 3.12 (64-bit)
- A webcam
- Internet connection for the first setup

**How to Run**

1. Click the green **Code** button.
2. Select **Download ZIP**.
3. Extract the downloaded ZIP file.
4. Open the extracted project folder.
5. Double-click **Run.bat**.
6. Wait for the initial setup to finish.

Your webcam will open automatically. Show your hands
to the camera and start exploring the superpowers!

> On the first launch, Run.bat automatically creates
> a virtual environment and installs the required packages.
> Future launches will be faster.

Press `I` to view the gesture guide and `Q` to exit.

---

### 💻 Manual Installation (Optional)

If you prefer using the terminal, follow the steps below.

**1. Clone the repository** (or use Code → Download ZIP and extract it).

```powershell
git clone https://github.com/thisura-maleesha/PowerVerse-AI-Hand-Gesture-System.git
cd PowerVerse-AI-Hand-Gesture-System
```

**2. Install dependencies**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**3. Run the project**

```powershell
.\.venv\Scripts\python.exe main.py
```

**Try without a webcam:**

```powershell
.\.venv\Scripts\python.exe main.py --demo
```

Use `[` and `]` to switch between demo effects.

<a id="gesture-guide"></a>
## 🖐️ Gesture Guide

Light your hands from the front. Keep your wrists and fingertips in view. For a one-hand effect, lower your other hand out of the frame.

### One hand

| # | Effect | How to trigger it |
| --- | --- | --- |
| 01 | 🟠 **Golden Magic Shield** | Face your palm toward the camera and spread all five fingers. Move your hand slowly to guide the shield. |
| 02 | ✊ **Power Charge** | Make a fist and hold it still. A ring of fire builds around your hand. |
| 03 | 💥 **Charged Blast** | Hold the fist until **OPEN NOW** appears. Open the same hand fully within **1.5 seconds**, close to where you held the fist. |
| 04 | 🌀 **Circle Portal** | Extend only your index finger. Trace a large circle in the air over 1–3 seconds and finish where you started. Either direction works. |
| 05 | ✌️ **Repulsor Beam** | Make a V with your index and middle fingers. Aim the beam by changing the direction of your index finger. |
| 06 | 👌 **Energy Blast** | Touch the tips of your thumb and index finger to make an OK sign. Keep the other three fingers up, then separate the tips to release a ring. |
| 07 | 🔥 **Fingertip Fire** | Raise your index, middle and ring fingers. Fold in your little finger and keep your thumb tucked. |

### Two hands

| # | Effect | How to trigger it |
| --- | --- | --- |
| 08 | 🔵 **Energy Ball** | Show both open palms close together. Leave a small gap so the camera can see each hand separately. |
| 09 | 🟣 **Violet Portal** | Start with the Energy Ball and slowly move your open palms apart. Bring them closer to get the ball back. |
| 10 | ⚡ **Lightning Link** | Extend only the index finger on each hand. Point the fingertips toward each other and move them apart. |
| 11 | 🕸️ **Twin Webs** | On both hands, extend the thumb, index and little finger. Fold the middle and ring fingers. Lower both hands briefly to fire again. |
| 12 | 🟢 **Emerald Shield** | Hold two fists close together, then slowly pull them apart. The shield grows with the distance between them. |


<a id="keyboard-controls"></a>
## ⌨️ Keyboard Controls

Click the video window before using these shortcuts.

| Key | Action |
| --- | --- |
| `I` | Open or close the gesture guide |
| `H` | Hide or show the on-screen labels |
| `F` | Switch between Live and Eco mode |
| `R` | Clear the current effect and gesture history |
| `+` / `-` / `0` | Enlarge, shrink or reset the shields and Power Charge |
| `D` / `K` | Show tracking details or draw the hand landmarks |
| `A` / `S` / `G` | Toggle the palm glow, golden shield or other effects |
| `V` | Start or stop the built-in video recorder |
| `Q` / `Esc` | Save any active clip and exit |

## 💡 Quick Tips

- Keep your hands clearly visible in good lighting.
- Press `F` to switch to Eco mode if the video is slow.
- Press `V` to record a demo. Videos are saved in `Recordings/`.
- The camera feed is processed locally.

## 👨‍💻 Developer

<div align="center">

### Thisura Maleesha

Passionate about AI, Software Development & Creative Technology.

[![GitHub](https://img.shields.io/badge/GitHub-Thisura%20Maleesha-181717?style=for-the-badge&logo=github)](https://github.com/thisura-maleesha)

---

**⚡ Where AI meets imagination.**

⭐ Like this project? Give it a star!

</div>

---

