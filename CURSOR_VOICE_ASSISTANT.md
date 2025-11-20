# 🎤 Voice Typing Assistant — v2 (AI-Enhanced Voice-to-Text)

**Owner:** Arnis (AP)  
**Environment:** Linux laptop (RTX 4060), Python 3.10+  
**Status:** v2 Complete ✅

---

## 🎯 Goal

A **super-fast, accurate, local** voice assistant with AI enhancement that:

- Activates with **hotkeys** (F2, F3, F4)
- Records from the **microphone** while the hotkey is active (toggle)
- Transcribes with **faster-whisper (small model)**
- Optionally **transforms** text with AI before typing
- **Types** the result into the **currently active window**  
  (browser, text editor, IDE, etc.)

### Three Modes:

1. **F2 (Normal)**: Direct voice-to-text (offline, fast)
2. **F3 (Professional)**: AI transforms casual speech into professional business language
3. **F4 (Formal)**: AI transforms speech into formal, official language

---

## 📁 Project Layout

```bash
AP_STTv1/
  ├── CURSOR_VOICE_ASSISTANT.md      # this file (specification)
  ├── voice_typing_assistant.py      # main script (v2 complete)
  ├── requirements.txt               # Python dependencies
  ├── README.md                      # user-facing documentation
  ├── .env.example                   # template for API key
  └── .gitignore                     # git ignore file
```

---

## 📦 Dependencies

### Python Packages

```txt
faster-whisper
sounddevice
soundfile
numpy
pynput
pyautogui
openai
python-dotenv
```

### System Dependencies (Ubuntu)

```bash
sudo apt update
sudo apt install ffmpeg portaudio19-dev
```

---

## 🚀 Implementation Details

### Core Features (v1)

1. **Model choice**
   - `faster-whisper` with model: **`small`**
   - Device: **`cuda`** (optional, auto-falls back to CPU)
   - `compute_type="float16"` for GPU, `"int8"` for CPU

2. **Latency optimization**
   - Optimized for **short phrases** (3–10 seconds)
   - **Greedy decoding** (`beam_size=1`) for speed
   - Minimal overhead

3. **Global hotkey behavior**
   - Default hotkey: **`F2`** (normal mode)
   - On first press: **start recording**
   - On second press: **stop recording → transcribe → type**

4. **Typing into active window**
   - Uses `pyautogui.typewrite(text)` to type into focused window
   - Universal — works in any text field

5. **Robust audio handling**
   - Sample rate: **16000 Hz**, mono
   - `sounddevice.InputStream` + callback for chunk collection
   - Thread-safe buffer management

### AI Enhancement Features (v2) ✨

6. **Multi-mode hotkeys**
   - **F2**: Normal transcription (offline)
   - **F3**: Professional transformation (requires OpenAI API)
   - **F4**: Formal transformation (requires OpenAI API)

7. **AI Text Transformation**
   - Uses OpenAI API (GPT-5.1)
   - Transforms transcribed text based on selected mode
   - Falls back to original text if API fails
   - Cost-effective (~$0.0003 per transformation)

8. **Environment-based configuration**
   - API key stored in `.env` file
   - `python-dotenv` for environment variable loading
   - Graceful degradation if API key not set

9. **Production-ready**
   - Debug mode toggle (`DEBUG_MODE = False` by default)
   - Clean terminal output
   - Error handling and fallbacks

---

## 🧠 Architecture

### Components

- **Main thread**: Keyboard listener for hotkey detection
- **Background thread**: Audio chunk collector
- **Audio callback**: Collects audio chunks in real-time
- **Toggle logic**: Tracks recording state per hotkey
- **AI transformation**: Optional post-processing via OpenAI API

### Key Functions

```python
# Audio handling
audio_callback(...)           # Captures audio chunks
record_audio_stream()         # Background collector thread

# Recording control
start_recording(mode)         # Begins recording with mode context
stop_recording_and_transcribe(mode)  # Stops, transcribes, transforms, types

# AI transformation
transform_with_ai(text, mode) # Sends to OpenAI API for transformation

# Hotkey handling
on_press(key)                 # Detects F2/F3/F4 and toggles recording

# Main
main()                        # Entry point, starts threads and listeners
```

---

## 🔑 Configuration

### Basic Settings

```python
MODEL_SIZE = "small"          # Whisper model size
USE_GPU = False               # GPU acceleration (requires CUDA + cuDNN)
SAMPLE_RATE = 16000          # Audio sample rate
DEBUG_MODE = False            # Debug output toggle
```

### AI Settings

```python
ENABLE_AI_FEATURES = True     # Enable F3/F4 modes
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # From .env
OPENAI_MODEL = "gpt-5.1"      # OpenAI model
```

---

## 📝 AI Prompts

### Professional Mode (F3)

```
You are a professional business communication expert. Rewrite the following 
casual text into polished, professional business language suitable for emails, 
messages, or formal communication.

Rules:
- Keep the core message and intent
- Fix grammar and spelling
- Make it polite and clear
- Use appropriate business tone
- Keep it concise
- Output ONLY the rewritten text, nothing else
```

### Formal Mode (F4)

```
You are an expert in formal and official communication. Rewrite the following 
text to be highly formal, official, and appropriate for official documents, 
formal reports, or high-level business correspondence.

Rules:
- Elevate vocabulary and sentence structure
- Ensure utmost politeness and respect
- Remove any colloquialisms or informalities
- Maintain the original meaning
- Output ONLY the rewritten text, nothing else
```

---

## 🎯 Usage Guidelines

### For End Users

1. Click away from terminal before using hotkeys
2. F2 for exact transcription (offline)
3. F3 for professional business language (requires API key)
4. F4 for formal/official language (requires API key)
5. Ctrl+C to exit

### For Developers

- Keep v1 (normal mode) fully independent and offline
- v2 (AI modes) should gracefully degrade if API unavailable
- Maintain clean separation between core STT and AI transformation
- Use environment variables for secrets
- Follow thread-safe patterns for audio/recording state

---

## 🔮 Future Enhancements (v3+)

Potential future additions:

- Local LLM support (Ollama, LM Studio) for offline AI transformation
- Custom AI prompts/modes
- Configurable hotkeys via config file
- Multi-language support
- Voice command actions (not just typing)

---

## 📊 Performance

- **Normal mode (F2)**: ~1-2 seconds transcription latency (CPU)
- **AI modes (F3/F4)**: +1-2 seconds for OpenAI API call
- **Model loading**: ~2-5 seconds on first run (downloads model)
- **Memory usage**: ~500MB (small model)
- **GPU acceleration**: 3-5x faster (requires CUDA + cuDNN)

---

## ✅ Status

- **v1 (Core Voice Typing)**: Complete ✅
- **v2 (AI Enhancement)**: Complete ✅
- **Production Ready**: Yes ✅
- **Documentation**: Complete ✅

---

✅ **End of specification — v2 complete and production-ready.**
