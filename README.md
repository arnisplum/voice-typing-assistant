# Voice Typing Assistant v1

A fast, local voice-to-text assistant that transcribes your speech and types it into the currently active window.

## Features

- **Push-to-talk**: Press `F2` to start/stop recording
- **Fast transcription**: Uses faster-whisper with CUDA acceleration (small model, float16)
- **Universal typing**: Works in any text field (Cursor, Gmail, browser, text editors, etc.)
- **Completely offline**: No network required, all processing happens locally

## Requirements

- Python 3.10 or higher
- NVIDIA GPU with CUDA support (RTX 4060 or similar)
- Linux (tested on Ubuntu)
- Microphone

## Installation

### 1. System Dependencies

Install FFmpeg and PortAudio (required for audio processing):

```bash
sudo apt update
sudo apt install ffmpeg portaudio19-dev
```

**Note**: `portaudio19-dev` is required by `sounddevice` for microphone access.

### 2. Python Dependencies

**Important**: Modern Linux distributions require using a virtual environment to avoid conflicts with system packages.

#### Option A: Virtual Environment (Recommended)

Create and activate a virtual environment:

```bash
cd /home/arnis/Documents/AP_STTv1
python3 -m venv venv
source venv/bin/activate
```

Then install Python packages:

```bash
pip install -r requirements.txt
```

**Note**: You'll need to activate the virtual environment each time you want to run the assistant:
```bash
source venv/bin/activate
python voice_typing_assistant.py
```

#### Option B: Install packages individually

If using a virtual environment:

```bash
pip install faster-whisper sounddevice soundfile numpy pynput pyautogui
```

#### Option C: Use pipx (Alternative)

If you prefer using `pipx` for isolated installations:

```bash
sudo apt install pipx
pipx install faster-whisper sounddevice soundfile numpy pynput pyautogui
```

### 3. CUDA Setup (Optional - for GPU acceleration)

**For GPU acceleration**, you need both CUDA and cuDNN installed:

#### Check CUDA Installation
```bash
nvidia-smi  # Should show your GPU and CUDA version
```

#### Install cuDNN (Required for GPU)

**Option A: Install via pip (Easiest - Linux only)**
```bash
# For CUDA 12 (most common)
pip install nvidia-cudnn-cu12

# For CUDA 11, use:
# pip install nvidia-cudnn-cu11
```

**Option B: Install from NVIDIA (Official method)**
1. Download cuDNN from [NVIDIA Developer](https://developer.nvidia.com/cudnn)
2. Extract and copy libraries to your CUDA installation directory
3. Set `LD_LIBRARY_PATH` if needed

**Note**: The script will automatically fall back to CPU if CUDA/cuDNN is not available (slower but works).

## Usage

1. **If using a virtual environment**, activate it first:

```bash
cd /home/arnis/Documents/AP_STTv1
source venv/bin/activate
```

2. Run the assistant:

```bash
python voice_typing_assistant.py
```

3. Wait for the model to load (first run may take a moment to download the model).

4. When you see "Assistant ready. Press F2 to talk.", you can start using it:

   - **⚠️ IMPORTANT**: Click away from the terminal window first! (Click on a browser, text editor, or any other window)
   - **Press `F2`** to start recording
   - Speak into your microphone
   - **Press `F2` again** to stop recording and transcribe
   - The transcribed text will automatically be typed into the currently active window

   **Note**: The terminal may intercept F2 when it has focus, so click on another window before using the hotkey.

5. Press `Ctrl+C` to exit the assistant.

## Configuration

You can modify the configuration at the top of `voice_typing_assistant.py`:

- `MODEL_SIZE`: Whisper model size (default: `"small"` for speed/accuracy balance)
- `USE_GPU`: Enable/disable GPU acceleration (default: `True`)
- `SAMPLE_RATE`: Audio sample rate (default: `16000` Hz)

## Troubleshooting

### Hotkey not working

- Make sure no other application is using `F2`
- Try running with `sudo` if permission issues occur (not recommended for security)
- Check that `pynput` has proper permissions to listen to global hotkeys
- If `F2` conflicts with your system, you can change it in the code (look for `keyboard.Key.f2` in `voice_typing_assistant.py`)

### No audio captured

- Check that your microphone is working and selected as the default input device
- Verify microphone permissions in your system settings
- Try listing available audio devices: `python -c "import sounddevice as sd; print(sd.query_devices())"`

### CUDA/cuDNN errors

If you see errors like "Unable to load libcudnn" or "Invalid handle":
- The script will automatically fall back to CPU mode (slower but works)
- To fix CUDA: Install cuDNN libraries matching your CUDA version
- Verify CUDA installation: `nvidia-smi`
- Check that PyTorch/CUDA libraries are properly installed
- The script now handles CUDA errors gracefully and falls back to CPU automatically

### Typing not working in some applications

- Some applications may block programmatic typing for security reasons
- Try a small delay before typing (already included in the script)
- Some applications may require the window to be in focus

### Slow transcription

- Ensure CUDA is being used (check the console output)
- Try reducing `MODEL_SIZE` to `"tiny"` or `"base"` for faster (but less accurate) transcription
- Check GPU utilization with `nvidia-smi` while running

## Architecture

- **Main thread**: Keyboard listener for hotkey detection
- **Background thread**: Audio chunk collector
- **Audio callback**: Collects audio chunks into a queue
- **Toggle logic**: Tracks recording state, starts/stops on hotkey press

## Notes

- v1 is focused on fast voice-to-text typing only
- v2 features (text transformation hotkeys) are planned for future releases
- All processing is local - no data is sent to external services

## License

This project is for personal use.

