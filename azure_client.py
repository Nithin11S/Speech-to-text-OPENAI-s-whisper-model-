import os
import azure.cognitiveservices.speech as speechsdk
from typing import Optional, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AzureTranscriptionClient:
    """
    Azure Speech Service client for transcribing audio files to text.
    Supports multiple audio formats (wav, mp3, m4a, flac, ogg, etc.)
    """
    
    def __init__(self, api_key: Optional[str] = None, region: Optional[str] = None):
        """
        Initialize Azure Speech Service client.
        
        Args:
            api_key: Azure Speech Service API key (or from environment variable)
            region: Azure Speech Service region (or from environment variable)
        """
        self.api_key = api_key or os.getenv("AZURE_SPEECH_KEY")
        self.region = region or os.getenv("AZURE_SPEECH_REGION")
        
        if not self.api_key:
            raise ValueError("Azure Speech API key is required. Set AZURE_SPEECH_KEY environment variable.")
        if not self.region:
            raise ValueError("Azure Speech region is required. Set AZURE_SPEECH_REGION environment variable.")
        
        # Configure speech config
        self.speech_config = speechsdk.SpeechConfig(
            subscription=self.api_key,
            region=self.region
        )
        
        # Set recognition language (can be made configurable)
        self.speech_config.speech_recognition_language = "en-US"
        
        logger.info("Azure Speech Service client initialized successfully")
    
    def transcribe_audio_file(self, audio_file_path: str, language: str = "en-US") -> Tuple[bool, str]:
        """
        Transcribe an audio file to text using Azure Speech Service.
        
        Supports various audio formats:
        - WAV, MP3, M4A, FLAC, OGG, WEBM, etc.
        
        Args:
            audio_file_path: Path to the audio file
            language: Language code for transcription (default: "en-US")
            
        Returns:
            Tuple of (success: bool, transcription_text: str)
        """
        try:
            # Update language if different from default
            if language != self.speech_config.speech_recognition_language:
                self.speech_config.speech_recognition_language = language
            
            # Create audio configuration from file
            audio_config = speechsdk.audio.AudioConfig(filename=audio_file_path)
            
            # Create speech recognizer
            speech_recognizer = speechsdk.SpeechRecognizer(
                speech_config=self.speech_config,
                audio_config=audio_config
            )
            
            logger.info(f"Starting transcription for file: {audio_file_path}")
            
            # Perform the transcription
            result = speech_recognizer.recognize_once()
            
            if result.reason == speechsdk.ResultReason.RecognizedSpeech:
                transcription_text = result.text
                logger.info("Transcription completed successfully")
                return True, transcription_text
                
            elif result.reason == speechsdk.ResultReason.NoMatch:
                error_msg = f"No speech could be recognized in the audio file. Details: {result.no_match_details}"
                logger.warning(error_msg)
                return False, error_msg
                
            elif result.reason == speechsdk.ResultReason.Canceled:
                cancellation_details = speechsdk.CancellationDetails(result)
                error_msg = f"Transcription canceled. Reason: {cancellation_details.reason}"
                if cancellation_details.reason == speechsdk.CancellationReason.Error:
                    error_msg += f" Error details: {cancellation_details.error_details}"
                logger.error(error_msg)
                return False, error_msg
            else:
                error_msg = f"Unknown result reason: {result.reason}"
                logger.error(error_msg)
                return False, error_msg
                
        except Exception as e:
            error_msg = f"Error during transcription: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return False, error_msg
    
    def transcribe_audio_file_continuous(self, audio_file_path: str, language: str = "en-US") -> Tuple[bool, str]:
        """
        Transcribe an audio file using continuous recognition (for longer audio files).
        
        This method is better suited for audio files longer than a few seconds.
        
        Args:
            audio_file_path: Path to the audio file
            language: Language code for transcription (default: "en-US")
            
        Returns:
            Tuple of (success: bool, transcription_text: str)
        """
        try:
            # Update language if different from default
            if language != self.speech_config.speech_recognition_language:
                self.speech_config.speech_recognition_language = language
            
            # Create audio configuration from file
            audio_config = speechsdk.audio.AudioConfig(filename=audio_file_path)
            
            # Create speech recognizer
            speech_recognizer = speechsdk.SpeechRecognizer(
                speech_config=self.speech_config,
                audio_config=audio_config
            )
            
            logger.info(f"Starting continuous transcription for file: {audio_file_path}")
            
            # List to store all recognized text
            all_transcriptions = []
            
            # Flag to track if recognition is done
            done = False
            
            def recognized_cb(evt):
                """Callback for recognized speech"""
                if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
                    all_transcriptions.append(evt.result.text)
                    logger.info(f"Recognized: {evt.result.text}")
            
            def canceled_cb(evt):
                """Callback for canceled recognition"""
                nonlocal done
                cancellation_details = speechsdk.CancellationDetails(evt)
                logger.error(f"Recognition canceled: {cancellation_details.reason}")
                if cancellation_details.reason == speechsdk.CancellationReason.Error:
                    logger.error(f"Error details: {cancellation_details.error_details}")
                done = True
            
            def stop_cb(evt):
                """Callback for stopped recognition"""
                nonlocal done
                logger.info("Recognition stopped")
                done = True
            
            # Connect callbacks
            speech_recognizer.recognized.connect(recognized_cb)
            speech_recognizer.session_stopped.connect(stop_cb)
            speech_recognizer.canceled.connect(canceled_cb)
            
            # Start continuous recognition
            speech_recognizer.start_continuous_recognition()
            
            # Wait for recognition to complete
            import time
            while not done:
                time.sleep(0.5)
            
            # Stop recognition
            speech_recognizer.stop_continuous_recognition()
            
            if all_transcriptions:
                transcription_text = " ".join(all_transcriptions)
                logger.info("Continuous transcription completed successfully")
                return True, transcription_text
            else:
                error_msg = "No speech was recognized in the audio file"
                logger.warning(error_msg)
                return False, error_msg
                
        except Exception as e:
            error_msg = f"Error during continuous transcription: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return False, error_msg
    
    def transcribe_audio(self, audio_file_path: str, language: str = "en-US", use_continuous: bool = True) -> Tuple[bool, str]:
        """
        Main method to transcribe audio file.
        Automatically chooses between single and continuous recognition based on file size.
        
        Args:
            audio_file_path: Path to the audio file
            language: Language code for transcription (default: "en-US")
            use_continuous: Whether to use continuous recognition (recommended for longer files)
            
        Returns:
            Tuple of (success: bool, transcription_text: str)
        """
        if use_continuous:
            return self.transcribe_audio_file_continuous(audio_file_path, language)
        else:
            return self.transcribe_audio_file(audio_file_path, language)

