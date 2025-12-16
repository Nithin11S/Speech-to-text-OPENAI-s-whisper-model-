import streamlit as st
import os
import tempfile
from pathlib import Path
from whisper_client import WhisperTranscriptionClient
import logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Audio Transcription",
    page_icon="🎤",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        margin: 1rem 0;
    }
    .error-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'transcription_text' not in st.session_state:
    st.session_state.transcription_text = None
if 'transcription_success' not in st.session_state:
    st.session_state.transcription_success = False
if 'audio_file_name' not in st.session_state:
    st.session_state.audio_file_name = None
if 'whisper_model' not in st.session_state:
    st.session_state.whisper_model = None
if 'current_model_size' not in st.session_state:
    st.session_state.current_model_size = None
# Chatbot session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'azure_gpt_client' not in st.session_state:
    st.session_state.azure_gpt_client = None
if 'chatbot_initialized' not in st.session_state:
    st.session_state.chatbot_initialized = False

def save_transcription_to_file(text: str, filename: str) -> str:
    """
    Save transcription text to a temporary file.
    
    Args:
        text: Transcription text
        filename: Original audio filename
        
    Returns:
        Path to the saved text file
    """
    # Create outputs directory if it doesn't exist
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)
    
    # Generate output filename
    base_name = Path(filename).stem
    output_path = outputs_dir / f"{base_name}_transcription.txt"
    
    # Write text to file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(text)
    
    return str(output_path)

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">🎤 Audio Transcription Service</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model size selection
        model_size = st.selectbox(
            "Whisper Model Size",
            options=["tiny", "base", "small", "medium", "large"],
            index=1,  # Default to "base"
            help="Larger models are more accurate but slower. 'base' is recommended for most use cases."
        )
        
        # Language selection - English only
        language = st.selectbox(
            "Select Language",
            options=["en", "en-US", "en-GB"],
            index=0,
            help="Select English variant for transcription. Output will be in English."
        )
        
        st.markdown("---")
        st.markdown("### 📋 Supported Formats")
        st.markdown("""
        - WAV
        - MP3
        - M4A
        - FLAC
        - OGG
        - WEBM
        """)
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload Audio File")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose an audio file",
            type=['wav', 'mp3', 'm4a', 'flac', 'ogg', 'webm', 'aac', 'wma'],
            help="Upload an audio file to transcribe"
        )
        
        if uploaded_file is not None:
            # Display file information
            file_details = {
                "Filename": uploaded_file.name,
                "FileType": uploaded_file.type,
                "FileSize": f"{uploaded_file.size / 1024:.2f} KB"
            }
            st.json(file_details)
            
            # Transcribe button
            if st.button("🎯 Transcribe Audio", type="primary", use_container_width=True):
                with st.spinner("Processing audio file... Please wait."):
                    try:
                        # Save uploaded file temporarily
                        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                            tmp_file.write(uploaded_file.getbuffer())
                            tmp_file_path = tmp_file.name
                        
                        # Initialize Whisper client (with caching)
                        try:
                            # Check if we need to load/reload the model
                            if (st.session_state.whisper_model is None or 
                                st.session_state.current_model_size != model_size):
                                with st.spinner(f"Loading Whisper model ({model_size})... This may take a moment on first use."):
                                    whisper_client = WhisperTranscriptionClient(model_size=model_size)
                                    st.session_state.whisper_model = whisper_client
                                    st.session_state.current_model_size = model_size
                            else:
                                # Reuse cached model
                                whisper_client = st.session_state.whisper_model
                        except Exception as e:
                            error_msg = str(e)
                            st.error(f"❌ Error loading Whisper model: {error_msg}")
                            
                            # Provide specific help for common errors
                            if "Invalid argument" in error_msg or "Errno 22" in error_msg:
                                st.warning("""
                                **Windows Path Length Issue Detected**
                                
                                This is a common Windows issue. Try:
                                1. Use a smaller model (tiny or base) instead of medium/large
                                2. Delete the cache folder: `.whisper_cache` in your project directory
                                3. Restart the app and try again
                                4. If the issue persists, try moving your project to a shorter path (e.g., `C:\\Transcribe`)
                                """)
                            else:
                                st.info("💡 Make sure you have installed openai-whisper and ffmpeg. If the error persists, try deleting the `.whisper_cache` folder and restarting.")
                            
                            os.unlink(tmp_file_path)
                            return
                        
                        # Convert language code to Whisper format (use "en" for all English variants)
                        lang_code = "en" if language.startswith("en") else language
                        
                        # Always use song-optimized parameters for better transcription
                        # This works for all languages and improves quality with background music
                        is_song = True
                        
                        # Transcribe audio - output will be in the selected language
                        success, result = whisper_client.transcribe_audio(
                            tmp_file_path,
                            language=lang_code,
                            is_song=is_song
                        )
                        
                        # Clean up temporary file
                        os.unlink(tmp_file_path)
                        
                        # Store results in session state
                        st.session_state.transcription_success = success
                        st.session_state.transcription_text = result if success else None
                        st.session_state.audio_file_name = uploaded_file.name
                        
                        if success:
                            st.success("✅ Transcription completed successfully!")
                        else:
                            st.error(f"❌ Transcription failed: {result}")
                            
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        logger.error(f"Transcription error: {str(e)}", exc_info=True)
    
    with col2:
        st.header("📄 Transcription Preview")
        
        if st.session_state.transcription_text:
            # Display transcription preview
            st.markdown("### Transcribed Text:")
            st.text_area(
                "Preview",
                value=st.session_state.transcription_text,
                height=400,
                disabled=True,
                label_visibility="collapsed"
            )
            
            # Download button
            output_file_path = save_transcription_to_file(
                st.session_state.transcription_text,
                st.session_state.audio_file_name
            )
            
            with open(output_file_path, 'r', encoding='utf-8') as f:
                st.download_button(
                    label="📥 Download Transcription (TXT)",
                    data=f.read(),
                    file_name=f"{Path(st.session_state.audio_file_name).stem}_transcription.txt",
                    mime="text/plain",
                    use_container_width=True,
                    type="primary"
                )
            
            # Display file info
            st.info(f"📝 Transcription saved to: `{output_file_path}`")
            
        else:
            st.info("👈 Upload an audio file and click 'Transcribe Audio' to see the transcription here.")
    
    # Chatbot Section
    st.markdown("---")
    st.header("💬 Chat with Your Transcription")
    
    if st.session_state.transcription_text:
        # Initialize Azure GPT client (only once)
        if not st.session_state.chatbot_initialized:
            try:
                from azure_gpt_client import AzureGPTClient
                st.session_state.azure_gpt_client = AzureGPTClient()
                st.session_state.chatbot_initialized = True
                st.success("✅ Chatbot ready! Ask questions about your transcription.")
            except Exception as e:
                st.error(f"❌ Error initializing chatbot: {str(e)}")
                st.info("💡 Make sure you have set AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT in your .env file")
        
        # Display chat history
        if st.session_state.chat_history:
            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.write(message["content"])
        
        # Chat input
        user_question = st.chat_input("Ask a question about the transcription...")
        
        if user_question and st.session_state.azure_gpt_client:
            # Add user message to chat
            st.session_state.chat_history.append({"role": "user", "content": user_question})
            
            # Get response from GPT
            with st.spinner("Thinking..."):
                try:
                    # Prepare conversation history (excluding system messages)
                    conversation_history = [
                        msg for msg in st.session_state.chat_history[:-1] 
                        if msg["role"] in ["user", "assistant"]
                    ]
                    
                    response = st.session_state.azure_gpt_client.chat(
                        user_message=user_question,
                        transcription_context=st.session_state.transcription_text,
                        conversation_history=conversation_history
                    )
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
                    st.rerun()  # Refresh to show new messages
                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.chat_history.append({"role": "assistant", "content": f"Sorry, I encountered an error: {error_msg}"})
                    st.rerun()
        
        # Clear chat button
        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat History", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()
    else:
        st.info("👈 Transcribe an audio file first to start chatting about it!")

if __name__ == "__main__":
    main()

