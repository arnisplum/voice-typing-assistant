# 🎤 Cursor Voice Assistant — v1 (Fast Push-to-Talk → Type in Active Window)

**Owner:** Arnis (AP)  
**Environment:** Linux laptop (RTX 4060), Python 3.10+  
**Purpose:** This file tells **Cursor** exactly how to build and evolve the **Voice Typing Assistant**.

---

## 🎯 Goal

Create a **super-fast, accurate, local** voice assistant that:

- Activates with a **hotkey** (default: `F2`)
- Records from the **microphone** while the hotkey is active (toggle)
- Transcribes with **faster-whisper (small, CUDA, float16)**
- **Types** the recognized text into the **currently active window**  
  (Cursor chat, Gmail, Google search, WhatsApp Web, Docs, etc.)
- Runs entirely **locally** (no network required for v1)

Later (v2)(after deploying v1), we will add **extra hotkeys** that transform selected text:

1. Make text **more professional** (for emails / work chats).  
2. Make text more like a **Cursor chat prompt** (dev-style, clear, expanded).  

But **v1 is only the fast voice → text typer.**

---

## 📁 Project Layout

Cursor should assume the following folder structure in this repo/project:

```bash
AP_STTv1/
  ├── CURSOR_VOICE_ASSISTANT.md      # this file
  ├── voice_typing_assistant.py      # main v1 script (push-to-talk → type)
  ├── requirements.txt               # Python deps
  ├── README.md                      # user-facing usage
  └── (future) keybind_actions.py    # v2: text transform actions
```

---

## 📦 Dependencies (v1)

Cursor should ensure the following **Python packages** are available:

```txt
faster-whisper
sounddevice
soundfile
numpy
pynput
pyautogui
```

### System dependencies (Ubuntu)

```bash
sudo apt update
sudo apt install ffmpeg
```

---

## 🚀 v1 — Implementation Rules (Fast + Accurate)

Cursor MUST follow these rules when editing or extending `voice_typing_assistant.py`:

1. **Model choice**
   - Use `faster-whisper` with model: **`small`**
   - Device: **`cuda`** (RTX 4060)
   - `compute_type="float16"` for speed

2. **Latency over everything**
   - Optimize for **snappy transcription** of short phrases (3–10 seconds).
   - Use **greedy decoding** (`beam_size=1`) unless explicitly changed.
   - Disable unnecessary features (timestamps, VAD, etc.) for speed.

3. **Global hotkey behavior**
   - Default hotkey: **`F2`**
   - On first press: **start recording**
   - On second press: **stop recording → transcribe → type text into active window**

4. **Typing into active window**
   - Use `pyautogui.typewrite(text)` to send keystrokes to the currently focused window.
   - No app-specific integration — it must work in any text field.

5. **Robust audio handling**
   - Sample rate: **16000 Hz**, mono.
   - Use `sounddevice.InputStream` + callback to collect audio chunks in a buffer.
   - On stop: concatenate chunks → transcribe.

6. **No API usage in v1**
   - v1 is **completely offline**.
   - Do not call OpenAI or any online API from `voice_typing_assistant.py`.

7. **Keep code simple & readable**
   - Separate config block at the top (model size, hotkey, device).
   - Functions:
     - `start_recording()`
     - `stop_recording_and_transcribe()`
     - `audio_callback(...)`
     - `record_audio_stream()`
     - `on_press(key)`
     - `main()`

---

## 🧠 v1 — Reference Implementation (Base Script)

Cursor should treat this as the **authoritative base script** for v1 and only improve/extend it, not replace it entirely unless requested.

```python
import tempfile
import queue
import threading
import sys
import time

import numpy as np
import sounddevice as sd
from pynput import keyboard
from faster_whisper import WhisperModel
import pyautogui

# ---------- CONFIG ----------
HOTKEY = keyboard.Key.f2
MODEL_SIZE = "small"          # Fast + accurate
USE_GPU = True
DEVICE = "cuda" if USE_GPU else "cpu"
COMPUTE_TYPE = "float16" if USE_GPU else "int8"
SAMPLE_RATE = 16000
# ----------------------------

print("Starting Voice Typing Assistant (v1)...")
print(f"Press {HOTKEY} to start/stop recording. Ctrl+C to exit.\n")

print("Loading faster-whisper model (small, CUDA, float16)...")
model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
print("Model loaded.\n")

audio_queue = queue.Queue()
recording = False
recording_lock = threading.Lock()
audio_buffer = []


def audio_callback(indata, frames, time_info, status):
    \"\"\"Audio callback from sounddevice, called in a separate thread.\"\"\"
    if status:
        print(status, file=sys.stderr)
    with recording_lock:
        if recording:
            audio_queue.put(indata.copy())


def record_audio_stream():
    \"\"\"Continuously collect audio chunks from the queue into the buffer.\"\"\"
    global audio_buffer
    while True:
        chunk = audio_queue.get()
        with recording_lock:
            if recording:
                audio_buffer.append(chunk)


def start_recording():
    \"\"\"Begin a new recording session.\"\"\"
    global recording, audio_buffer
    with recording_lock:
        if recording:
            return
        audio_buffer = []
        recording = True
    print("🎤 Recording started... (press F2 again to stop)")


def stop_recording_and_transcribe():
    \"\"\"Stop recording, run transcription, and type the result.\"\"\"
    global recording, audio_buffer
    with recording_lock:
        if not recording:
            return
        recording = False

    print("⏹ Recording stopped. Processing audio...")

    if not audio_buffer:
        print("No audio captured.")
        return

    # Concatenate chunks
    audio_data = np.concatenate(audio_buffer, axis=0)

    # Convert to mono float32
    if audio_data.ndim > 1:
        audio_data = np.mean(audio_data, axis=1)
    audio_data = audio_data.astype(np.float32)

    # Write to a temporary WAV file for faster-whisper
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmpfile:
        import soundfile as sf
        sf.write(tmpfile.name, audio_data, SAMPLE_RATE)

        # Fast transcription settings for short phrases
        segments, info = model.transcribe(
            tmpfile.name,
            beam_size=1,                  # greedy (fast)
            best_of=1,
            vad_filter=False,
            without_timestamps=True,
            language="en",
            condition_on_previous_text=False,
            temperature=0.0,
        )

        text = "".join(segment.text for segment in segments).strip()

    if text:
        print(f"📝 Transcription: {text}")
        # Small delay to ensure focus is stable
        time.sleep(0.2)
        pyautogui.typewrite(text)
    else:
        print("No speech detected.")


def on_press(key):
    \"\"\"Keyboard hotkey handler.\"\"\"
    try:
        if key == HOTKEY:
            with recording_lock:
                if not recording:
                    start_recording()
                else:
                    stop_recording_and_transcribe()
    except Exception as e:
        print(f"Error in key handler: {e}")


def main():
    # Start background collector thread
    collector_thread = threading.Thread(target=record_audio_stream, daemon=True)
    collector_thread.start()

    # Start audio input stream
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=audio_callback,
    ):
        print("Audio stream started.")
        print("Assistant ready. Press F2 to talk.\n")

        # Keyboard listener for hotkey
        with keyboard.Listener(on_press=on_press) as listener:
            try:
                listener.join()
            except KeyboardInterrupt:
                print("Exiting...")


if __name__ == "__main__":
    main()
```

---

## 🔮 v2 Roadmap — Extra Hotkeys for Text Transformation

> ⚠ **Do not implement in v1 yet.**  
> Just keep the architecture clean so we can plug this in later.

In **v2**, we will add two more features triggered by **additional hotkeys**:

1. **Make text more professional (for work / emails)**  
   - User **selects text** in any app (Gmail, Docs, Slack, etc.).  
   - Press hotkey (e.g. `Ctrl+Alt+P`).  
   - Script reads the selected text (via clipboard), sends it to an **LLM (OpenAI / local)** with instruction:  
     > “Rewrite this text to sound professional, clear, and polite for a work email or business chat. Keep meaning, fix grammar.”  
   - Replace selected text with improved version.

2. **Make text more like a Cursor chat prompt (developer style)**  
   - User selects text.  
   - Press second hotkey (e.g. `Ctrl+Alt+C`).  
   - Script sends text to LLM with instruction:  
     > “Rewrite this text as a detailed, clear prompt for an AI coding assistant (like Cursor). Add missing context, structure it, and make it easier for the AI to act on.”  
   - Replace selected text with expanded version.

### v2 Implementation Notes for Cursor

- Put v2 logic into a separate module: `keybind_actions.py`.
- Use environment variables for API key (e.g. `OPENAI_API_KEY`).
- Use the same hotkey framework (`pynput`) and reuse as much of v1 structure as possible.
- Keep v1 voice typing path 100% independent and working even if v2 fails.

---

## 🧾 How to Instruct Cursor

When working inside this project, **always tell Cursor** something like:

> “Use `CURSOR_VOICE_ASSISTANT.md` as the master spec.  
> For now, only work on **v1**: the fast voice-to-text assistant that types into the active window.  
> Do not implement the v2 text transformation hotkeys yet, just keep the code modular so we can add them later.”

This ensures Cursor follows this file as the **source of truth**.

---

✅ **End of file — ready for use in Cursor.**
