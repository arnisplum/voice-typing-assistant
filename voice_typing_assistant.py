import tempfile
import queue
import threading
import sys
import time
import os

import numpy as np
import sounddevice as sd
import soundfile as sf
from pynput import keyboard
from faster_whisper import WhisperModel
import pyautogui
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# ---------- v1 CONFIG ----------
MODEL_SIZE = "small"
USE_GPU = False
DEVICE = "cuda" if USE_GPU else "cpu"
COMPUTE_TYPE = "float16" if USE_GPU else "int8"
SAMPLE_RATE = 16000
# -------------------------------

# ---------- v2 CONFIG ----------
ENABLE_AI_FEATURES = True
OPENAI_MODEL = "gpt-5.1"  # GPT-5.1 - full version
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DEBUG_MODE = False  # Set to True for debugging
# -------------------------------

print("Voice Typing Assistant v2")
print("F2 = Normal | F3 = Professional | F4 = Formal")
print("Ctrl+C to exit.\n")

# Initialize OpenAI client
openai_client = None
if ENABLE_AI_FEATURES and OPENAI_API_KEY:
    try:
        openai_client = OpenAI(api_key=OPENAI_API_KEY)
        print("✅ AI features enabled\n")
    except Exception as e:
        print(f"⚠️  AI features disabled: {e}\n")
        ENABLE_AI_FEATURES = False
elif ENABLE_AI_FEATURES:
    print("⚠️  AI features disabled: OPENAI_API_KEY not set")
    print("   Create .env file with your OpenAI API key to enable AI features\n")
    ENABLE_AI_FEATURES = False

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

# v2: Track recording mode (set when starting recording)
recording_mode = "normal"  # "normal", "professional", "formal"
current_hotkey = None  # Track which key started recording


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


def transform_with_ai(text, mode):
    """Transform text using GPT-4 mini."""
    if DEBUG_MODE:
        print(f"\n[DEBUG] === AI TRANSFORMATION START ===")
        print(f"[DEBUG] Input text: '{text}'")
        print(f"[DEBUG] Mode: {mode}")
        print(f"[DEBUG] ENABLE_AI_FEATURES: {ENABLE_AI_FEATURES}")
        print(f"[DEBUG] openai_client exists: {openai_client is not None}")
        print(f"[DEBUG] API key set: {bool(OPENAI_API_KEY)}")
        if OPENAI_API_KEY:
            print(f"[DEBUG] API key starts with: {OPENAI_API_KEY[:10]}...")
    
    if not ENABLE_AI_FEATURES or not openai_client:
        if DEBUG_MODE:
            print(f"[DEBUG] AI disabled, returning original text")
            print(f"[DEBUG] === AI TRANSFORMATION END ===\n")
        return text
    
    try:
        if mode == "professional":
            prompt = f"""You are a professional business communication expert. Your task is to rewrite casual text into polished, professional language.

Rewrite this text professionally: "{text}"

Output only the rewritten text, nothing else."""

        elif mode == "formal":
            prompt = f"""You are an expert in formal and official communication. Rewrite the following text to be highly formal, official, and appropriate for official documents, formal reports, or high-level business correspondence.

Rules:
- Elevate vocabulary and sentence structure
- Ensure utmost politeness and respect
- Remove any colloquialisms or informalities
- Maintain the original meaning
- Output ONLY the rewritten text, nothing else.

Text: {text}"""

        else:
            if DEBUG_MODE:
                print(f"[DEBUG] Unknown mode, returning original")
                print(f"[DEBUG] === AI TRANSFORMATION END ===\n")
            return text
        
        if DEBUG_MODE:
            print(f"[DEBUG] Sending prompt to OpenAI...")
            print(f"[DEBUG] Model: {OPENAI_MODEL}")
        
        print(f"🤖 AI transforming ({mode})...")
        
        response = openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=500
        )
        
        transformed = response.choices[0].message.content.strip()
        
        if DEBUG_MODE:
            print(f"[DEBUG] API call successful!")
            print(f"[DEBUG] Response length: {len(transformed)} chars")
            print(f"[DEBUG] Transformed text: '{transformed}'")
            print(f"[DEBUG] Text changed: {text != transformed}")
            print(f"[DEBUG] === AI TRANSFORMATION END ===\n")
        
        return transformed
        
    except Exception as e:
        print(f"⚠️  AI error: {e}")
        if DEBUG_MODE:
            print(f"[DEBUG] Full error: {str(e)}")
            print(f"[DEBUG] Returning original text")
            print(f"[DEBUG] === AI TRANSFORMATION END ===\n")
        return text


def start_recording(mode="normal"):
    """Begin a new recording session with specified mode."""
    global recording, audio_buffer, recording_mode
    with recording_lock:
        if recording:
            return
        audio_buffer = []
        recording = True
        recording_mode = mode
        
        if DEBUG_MODE:
            print(f"\n[DEBUG] Starting recording with mode: {mode}")
        
        if mode == "professional":
            print("🎤 Recording (→ professional)...")
        elif mode == "formal":
            print("🎤 Recording (→ formal)...")
        else:
            print("🎤 Recording (normal)...")
        
        if DEBUG_MODE:
            print(f"[DEBUG] Mode selected: {recording_mode}")


def stop_recording_and_transcribe():
    """Stop recording, transcribe, optionally transform with AI, and type."""
    global recording, audio_buffer, recording_mode
    with recording_lock:
        if not recording:
            return
        recording = False
        mode = recording_mode  # Capture mode before releasing lock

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

    if not text:
        print("No speech detected.")
        return

    if DEBUG_MODE:
        print(f"\n[DEBUG] STT Output: '{text}'")
        print(f"[DEBUG] Mode: {mode}")
        print(f"[DEBUG] AI Features Enabled: {ENABLE_AI_FEATURES}")
    
    # Transform with AI if needed
    if mode != "normal" and ENABLE_AI_FEATURES:
        if DEBUG_MODE:
            print(f"[DEBUG] Calling AI for transformation...")
        
        transformed_text = transform_with_ai(text, mode)
        
        if DEBUG_MODE:
            print(f"[DEBUG] Original STT: {text}")
            print(f"[DEBUG] AI {mode.title()}: {transformed_text}")
            print(f"[DEBUG] Transformation complete. Length: {len(text)} → {len(transformed_text)}")
        
        final_text = transformed_text
    else:
        if mode != "normal" and not ENABLE_AI_FEATURES:
            print(f"⚠️  AI features disabled, using original text")
        final_text = text
    
    # Show final output
    print(f"📝 {final_text}")

    # Type the text
    if DEBUG_MODE:
        print(f"[DEBUG] Typing: '{final_text[:50]}...' ({len(final_text)} chars)")
    
    time.sleep(0.2)
    pyautogui.typewrite(final_text)
    
    if DEBUG_MODE:
        print(f"[DEBUG] Typing complete\n")


def on_press(key):
    """Keyboard hotkey handler."""
    global last_hotkey_time, current_hotkey
    try:
        current_time = time.time()
        
        if key == keyboard.Key.f2:
            if DEBUG_MODE:
                print(f"[DEBUG] F2 pressed (recording={recording})")
            
            if (current_time - last_hotkey_time) > hotkey_debounce:
                last_hotkey_time = current_time
                current_hotkey = "f2"
                
                with hotkey_lock:
                    with recording_lock:
                        current_recording_state = recording
                    
                    if not current_recording_state:
                        start_recording("normal")
                    else:
                        stop_recording_and_transcribe()
                        
        elif key == keyboard.Key.f3:
            if DEBUG_MODE:
                print(f"[DEBUG] F3 pressed (recording={recording})")
            
            if (current_time - last_hotkey_time) > hotkey_debounce:
                last_hotkey_time = current_time
                current_hotkey = "f3"
                
                with hotkey_lock:
                    with recording_lock:
                        current_recording_state = recording
                    
                    if not current_recording_state:
                        start_recording("professional")
                    else:
                        stop_recording_and_transcribe()
                        
        elif key == keyboard.Key.f4:
            if DEBUG_MODE:
                print(f"[DEBUG] F4 pressed (recording={recording})")
            
            if (current_time - last_hotkey_time) > hotkey_debounce:
                last_hotkey_time = current_time
                current_hotkey = "f4"
                
                with hotkey_lock:
                    with recording_lock:
                        current_recording_state = recording
                    
                    if not current_recording_state:
                        start_recording("formal")
                    else:
                        stop_recording_and_transcribe()
    except Exception as e:
        print(f"Error: {e}")


def on_release(key):
    """Keyboard release handler."""
    # Not needed anymore since each key is independent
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
        print("Assistant ready.")
        print("Press F2 (normal), F3 (professional), or F4 (formal)")
        print("Note: Click away from terminal before using hotkeys\n")

        # Keyboard listener for hotkeys
        with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
            try:
                listener.join()
            except KeyboardInterrupt:
                print("\nExiting...")


if __name__ == "__main__":
    main()
