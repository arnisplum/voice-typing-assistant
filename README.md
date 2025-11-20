# Voice Typing Assistant v2

A fast, AI-enhanced voice-to-text assistant that transcribes your speech and optionally transforms it with AI before typing into any window.

## Features

- **Fast transcription**: Local speech-to-text using faster-whisper
- **Universal typing**: Works in any text field (browser, text editor, IDE, etc.)
- **Three modes**:
  - **Normal (F2)**: Direct voice-to-text transcription
  - **Professional (F3)**: AI transforms casual speech into polished business communication
  - **Formal (F4)**: AI transforms speech into formal, official language
- **Cost-effective**: Uses OpenAI GPT (~$0.0003 per transformation)
- **Offline core**: Basic voice typing works without internet

## Requirements

- Python 3.10 or higher
- Linux (tested on Ubuntu)
- Microphone
- OpenAI API key (for Professional/Formal modes)

## Installation

### 1. System Dependencies

```bash
sudo apt update
sudo apt install ffmpeg portaudio19-dev
```

### 2. Python Setup

Create a virtual environment and install dependencies:

```bash
cd /path/to/AP_STTv1
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. OpenAI API Key

Create a `.env` file in the project root:

```bash
echo "OPENAI_API_KEY=your_api_key_here" > .env
```

Get your API key from [platform.openai.com/api-keys](https://platform.openai.com/api-keys)

**Note**: Without an API key, the assistant still works in Normal mode (F2).

## Usage

1. Activate the virtual environment:

```bash
cd /path/to/AP_STTv1
source venv/bin/activate
```

2. Run the assistant:

```bash
python voice_typing_assistant.py
```

3. When you see "Assistant ready", click on the window where you want to type (browser, text editor, etc.)

4. Use the hotkeys:

   - **F2 (Normal)**: Press to start/stop recording → Types exact transcription
   - **F3 (Professional)**: Press to start/stop recording → AI makes text professional
   - **F4 (Formal)**: Press to start/stop recording → AI makes text formal

   **Important**: Click away from the terminal before using hotkeys!

5. Press `Ctrl+C` to exit.

## Examples

### Normal Mode (F2)
```
You say: "hello world this is a test"
→ Types: "hello world this is a test"
```

### Professional Mode (F3)
```
You say: "hey can you send me that file thanks"
→ Types: "Could you please send me that file? Thank you."

You say: "yeah I got it will check later"
→ Types: "Yes, I received it and will review it later."
```

### Formal Mode (F4)
```
You say: "I need that report by tomorrow"
→ Types: "I require that report to be submitted by tomorrow."

You say: "we should meet next week to discuss this"
→ Types: "We should convene next week to discuss this matter."
```

## Configuration

Edit `voice_typing_assistant.py` to customize:

- `MODEL_SIZE`: Whisper model size (default: `"small"`)
- `USE_GPU`: Enable GPU acceleration (default: `False`)
- `ENABLE_AI_FEATURES`: Enable/disable AI modes (default: `True`)
- `OPENAI_MODEL`: AI model to use (default: `"gpt-5.1"`)
- `DEBUG_MODE`: Show debug messages (default: `False`)

## Troubleshooting

### Hotkeys not working
- Click away from the terminal window before pressing F2/F3/F4
- Terminals intercept function keys when they have focus
- If F-keys conflict, change them in the code (`keyboard.Key.f2`, etc.)

### No audio captured
- Check microphone permissions in system settings
- Verify default audio device: `python -c "import sounddevice as sd; print(sd.query_devices())"`

### AI features not working
- Verify `.env` file exists with `OPENAI_API_KEY`
- Check API key is valid at [platform.openai.com](https://platform.openai.com)
- Ensure you have credits in your OpenAI account

### Slow transcription
- Enable GPU acceleration (`USE_GPU = True`) for faster processing
- Requires CUDA and cuDNN installed
- Script automatically falls back to CPU if GPU unavailable

## GPU Acceleration (Optional)

For faster transcription, install CUDA and cuDNN:

```bash
# Check if CUDA is available
nvidia-smi

# Install cuDNN via pip (for CUDA 12)
pip install nvidia-cudnn-cu12

# Enable GPU in the script
# Set USE_GPU = True in voice_typing_assistant.py
```

**Note**: GPU acceleration is optional. The script works fine on CPU.

## License

This project is for personal use.
