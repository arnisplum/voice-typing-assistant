import tempfile
import queue
import threading
import sys
import time

import numpy as np
import sounddevice as sd
import soundfile as sf
from pynput import keyboard
from faster_whisper import WhisperModel
import pyautogui

# ---------- CONFIG ----------
MODEL_SIZE = "small"
USE_GPU = False
DEVICE = "cuda" if USE_GPU else "cpu"
COMPUTE_TYPE = "float16" if USE_GPU else "int8"
SAMPLE_RATE = 16000
# ----------------------------

print("Voice Typing Assistant v1")
print("Press F2 to start/stop recording. Ctrl+C to exit.\n")

# Load model
print(f"Loading {MODEL_SIZE} model on {DEVICE.upper()}...")
try:
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    print("Ready.\n")
except Exception as e:
    print(f"Failed to load model: {e}")
    sys.exit(1)

audio_queue = queue.Queue()
recording = False
recording_lock = threading.Lock()
audio_buffer = []
hotkey_lock = threading.Lock()
last_hotkey_time = 0
hotkey_debounce = 0.3


def audio_callback(indata, frames, time_info, status):
    """Audio callback from sounddevice."""
    if status:
        print(status, file=sys.stderr)
    with recording_lock:
        if recording:
            audio_queue.put(indata.copy())


def record_audio_stream():
    """Continuously collect audio chunks from the queue."""
    global audio_buffer
    while True:
        chunk = audio_queue.get()
        with recording_lock:
            if recording:
                audio_buffer.append(chunk)


def start_recording():
    """Begin a new recording session."""
    global recording, audio_buffer
    with recording_lock:
        if recording:
            return
        audio_buffer = []
        recording = True
    print("🎤 Recording... (press F2 to stop)")


def stop_recording_and_transcribe():
    """Stop recording, transcribe, and type the result."""
    global recording, audio_buffer
    with recording_lock:
        if not recording:
            return
        recording = False

    print("⏹ Processing...")

    if not audio_buffer:
        print("No audio captured.")
        return

    # Concatenate and convert audio
    audio_data = np.concatenate(audio_buffer, axis=0)
    if audio_data.ndim > 1:
        audio_data = np.mean(audio_data, axis=1)
    audio_data = audio_data.astype(np.float32)

    # Transcribe
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmpfile:
            sf.write(tmpfile.name, audio_data, SAMPLE_RATE)
            segments, info = model.transcribe(
                tmpfile.name,
                beam_size=1,
                best_of=1,
                vad_filter=False,
                without_timestamps=True,
                language="en",
                condition_on_previous_text=False,
                temperature=0.0,
            )
            text = "".join(segment.text for segment in segments).strip()
    except Exception as e:
        print(f"Transcription error: {e}")
        return

    if text:
        print(f"📝 {text}")
        time.sleep(0.2)
        pyautogui.typewrite(text)
    else:
        print("No speech detected.")


def on_press(key):
    """Keyboard hotkey handler."""
    global last_hotkey_time
    try:
        current_time = time.time()
        
        if key == keyboard.Key.f2:
            if (current_time - last_hotkey_time) > hotkey_debounce:
                last_hotkey_time = current_time
                
                with hotkey_lock:
                    with recording_lock:
                        current_recording_state = recording
                    
                    if not current_recording_state:
                        start_recording()
                    else:
                        stop_recording_and_transcribe()
    except Exception as e:
        print(f"Error: {e}")


def on_release(key):
    """Keyboard release handler."""
    pass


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
        print("Assistant ready. Press F2 to talk.")
        print("(Click away from terminal before using F2)\n")

        # Keyboard listener for hotkey
        with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
            try:
                listener.join()
            except KeyboardInterrupt:
                print("\nExiting...")


if __name__ == "__main__":
    main()
