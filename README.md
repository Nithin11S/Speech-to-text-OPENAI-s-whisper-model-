# Audio Transcription Service

A Streamlit application for transcribing audio files to text using OpenAI's open-source Whisper model.

## Features

- 🎤 Upload audio files in multiple formats (WAV, MP3, M4A, FLAC, OGG, WEBM, etc.)
- 📝 Local transcription using OpenAI Whisper (no API keys required!)
- 👀 Preview transcribed text in the application
- 📥 Download transcription as a TXT file
- 💬 Interactive chatbot powered by Azure GPT to ask questions about transcriptions
- 🌍 Support for multiple languages with auto-detection
- 🆓 Completely free and open-source (Whisper runs locally)
- ⚡ Handles long audio files automatically

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Install FFmpeg (Required for audio processing)

Whisper requires FFmpeg to process audio files. Install it based on your operating system:

**Windows:**
- Download from [ffmpeg.org](https://ffmpeg.org/download.html)
- Or use Chocolatey: `choco install ffmpeg`
- Or use conda: `conda install -c conda-forge ffmpeg`

**macOS:**
```bash
brew install ffmpeg
```

**Linux:**
```bash
sudo apt update
sudo apt install ffmpeg
```

### 3. Configure Azure OpenAI (Optional - for Chatbot feature)

If you want to use the chatbot feature, create a `.env` file in the project root:

```env
AZURE_OPENAI_API_KEY=your_api_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o-mini
AZURE_OPENAI_API_VERSION=2024-02-15-preview
```

**Note:** The chatbot feature is optional. The transcription works without Azure OpenAI credentials.

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

## Usage

1. **Upload Audio File**: Click on the file uploader and select an audio file
2. **Configure Settings** (optional): 
   - Select the Whisper model size (tiny, base, small, medium, large)
     - `tiny`: Fastest, least accurate
     - `base`: Good balance (recommended for speech)
     - `small`: Better accuracy
     - `medium`: High accuracy (recommended for songs)
     - `large`: Best accuracy, slowest (best for songs)
   - Select the English variant (en, en-US, or en-GB)
     - The transcribed text will be generated in English
     - All variants output English text
   - **Note**: Song-optimized parameters are automatically applied for better transcription quality with background music
3. **Transcribe**: Click the "Transcribe Audio" button
   - Note: The first time you use a model size, it will be downloaded automatically
4. **Preview**: View the transcribed text in the preview panel (in the selected language)
5. **Download**: Click the download button to save the transcription as a TXT file
6. **Chat with Transcription**: After transcription, use the chatbot section to ask questions about the transcribed content (requires Azure OpenAI credentials)

## Supported Audio Formats

- WAV
- MP3
- M4A
- FLAC
- OGG
- WEBM
- AAC
- WMA

## Supported Languages

Currently configured for **English transcription only**:
- English (US) - `en-US`
- English (GB) - `en-GB`
- English (default) - `en`

The app is optimized for English audio transcription with song-optimized parameters automatically applied for better quality with background music.

## Project Structure

```
Transcribe/
├── app.py                 # Main Streamlit application
├── whisper_client.py      # OpenAI Whisper client
├── azure_gpt_client.py    # Azure OpenAI GPT client for chatbot
├── azure_client.py        # Azure Speech Service client (legacy, not used)
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables (create this file, not in repo)
└── README.md             # This file
```

## Notes

- **Whisper transcription is free!** No API keys required - runs completely locally on your machine
- **Chatbot feature** requires Azure OpenAI credentials (optional feature)
- The first time you use a model size, it will be downloaded (ranging from ~75MB for "tiny" to ~3GB for "large")
- Large audio files may take longer to process, especially with larger models
- The application uses temporary files that are cleaned up after processing
- Transcribed files are saved in the `outputs/` directory
- Whisper processing happens entirely on your local machine - no data is sent to external servers
- Chatbot queries are sent to Azure OpenAI API

## Troubleshooting

- **"Error loading Whisper model"**: Make sure you have installed `openai-whisper` and have an internet connection for the first model download
- **"No speech could be recognized"**: Check if the audio file contains clear speech and the correct language is selected
- **FFmpeg errors**: Make sure FFmpeg is installed and accessible in your system PATH
- **Slow transcription**: Try using a smaller model size (e.g., "tiny" or "base") for faster processing
- **Out of memory errors**: Use a smaller model size or process shorter audio files

