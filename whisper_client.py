import whisper
from typing import Optional, Tuple
import logging
import os
from pathlib import Path
import torch

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add FFmpeg to PATH if it exists in the project directory
def setup_ffmpeg_path():
    """Add local FFmpeg to PATH if it exists in the project directory."""
    project_dir = Path(__file__).parent
    
    # Try to find FFmpeg in common locations
    possible_paths = [
        project_dir / "ffmpeg-8.0.1-essentials_build" / "bin",
        project_dir / "ffmpeg" / "bin",
    ]
    
    # Also check for any directory starting with "ffmpeg" in the project
    for item in project_dir.iterdir():
        if item.is_dir() and "ffmpeg" in item.name.lower():
            bin_path = item / "bin"
            if bin_path.exists():
                possible_paths.append(bin_path)
    
    for ffmpeg_bin in possible_paths:
        if ffmpeg_bin.exists() and (ffmpeg_bin / "ffmpeg.exe").exists():
            ffmpeg_path = str(ffmpeg_bin.resolve())
            current_path = os.environ.get("PATH", "")
            if ffmpeg_path not in current_path:
                os.environ["PATH"] = ffmpeg_path + os.pathsep + current_path
                logger.info(f"Added FFmpeg to PATH: {ffmpeg_path}")
                return
    
    logger.warning("FFmpeg not found in project directory. Make sure FFmpeg is in your system PATH.")

# Setup FFmpeg path on module import
setup_ffmpeg_path()


class WhisperTranscriptionClient:
    """
    OpenAI Whisper client for transcribing audio files to text.
    Supports multiple audio formats and runs locally without API keys.
    """
    
    def __init__(self, model_size: str = "base"):
        """
        Initialize Whisper model.
        
        Args:
            model_size: Size of the Whisper model to use.
                       Options: "tiny", "base", "small", "medium", "large"
                       Larger models are more accurate but slower.
                       Default: "base" (good balance of speed and accuracy)
        """
        self.model_size = model_size
        logger.info(f"Loading Whisper model: {model_size}")
        
        try:
            # Set a custom cache directory to avoid Windows path length issues
            project_dir = Path(__file__).parent
            cache_dir = project_dir / ".whisper_cache"
            cache_dir.mkdir(exist_ok=True)
            
            logger.info(f"Using cache directory: {cache_dir}")
            
            # Load model with device specification (helps on Windows)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Using device: {device}")
            
            # Try loading with custom download_root to avoid Windows path issues
            try:
                self.model = whisper.load_model(
                    model_size, 
                    device=device,
                    download_root=str(cache_dir.resolve())
                )
            except (OSError, RuntimeError) as load_error:
                # If custom cache fails, try default location
                error_str = str(load_error)
                logger.warning(f"Failed to load with custom cache: {error_str}")
                
                # For Windows path issues, try using a shorter path
                if "Invalid argument" in error_str or (hasattr(load_error, 'errno') and load_error.errno == 22):
                    # Try with a very short cache path
                    short_cache = Path("C:/whisper_cache")
                    short_cache.mkdir(exist_ok=True)
                    logger.info(f"Trying shorter cache path: {short_cache}")
                    self.model = whisper.load_model(
                        model_size, 
                        device=device,
                        download_root=str(short_cache)
                    )
                else:
                    # For other errors, try default location
                    logger.info("Trying default Whisper cache location")
                    self.model = whisper.load_model(model_size, device=device)
            
            logger.info("Whisper model loaded successfully")
        except OSError as e:
            if "Invalid argument" in str(e) or e.errno == 22:
                error_msg = (
                    f"Error loading Whisper model: Windows path length issue detected.\n"
                    f"Try using a smaller model (tiny/base) or move the project to a shorter path.\n"
                    f"Original error: {str(e)}"
                )
                logger.error(error_msg)
                raise RuntimeError(error_msg) from e
            else:
                logger.error(f"Error loading Whisper model: {str(e)}")
                raise
        except Exception as e:
            logger.error(f"Error loading Whisper model: {str(e)}")
            raise
    
    def transcribe_audio(self, audio_file_path: str, language: Optional[str] = None, is_song: bool = False) -> Tuple[bool, str]:
        """
        Transcribe an audio file to text using Whisper.
        
        Args:
            audio_file_path: Path to the audio file
            language: Language code (e.g., "en", "es", "fr", "kn"). 
                     If None, Whisper will auto-detect the language.
            is_song: Whether the audio is a song (with background music).
                    If True, uses optimized parameters for better transcription of songs.
            
        Returns:
            Tuple of (success: bool, transcription_text: str)
        """
        try:
            logger.info(f"Starting transcription for file: {audio_file_path}")
            logger.info(f"Language: {language or 'auto-detect'}, Is Song: {is_song}")
            
            # Base transcription parameters
            transcribe_params = {
                "language": language,
                "verbose": False,
            }
            
            # Add optimized parameters for songs with background music
            if is_song:
                transcribe_params.update({
                    "temperature": 0.0,  # More deterministic output
                    "compression_ratio_threshold": 2.4,  # Helps filter out music noise
                    "logprob_threshold": -1.0,  # Lower threshold for better detection
                    "no_speech_threshold": 0.6,  # Better at detecting speech in music
                    "condition_on_previous_text": True,  # Better context understanding
                })
                logger.info("Using optimized parameters for song transcription")
            
            # Transcribe audio
            result = self.model.transcribe(audio_file_path, **transcribe_params)
            
            transcription_text = result["text"].strip()
            
            if transcription_text:
                logger.info("Transcription completed successfully")
                return True, transcription_text
            else:
                error_msg = "No speech could be recognized in the audio file"
                logger.warning(error_msg)
                return False, error_msg
                
        except Exception as e:
            error_msg = f"Error during transcription: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return False, error_msg

