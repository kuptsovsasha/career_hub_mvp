from openai import OpenAI
import logging
import os
from werkzeug.datastructures import FileStorage
from typing import Optional
from config import OPENAI_API_KEY, WHISPER_MODEL, ALLOWED_AUDIO_EXTENSIONS, MAX_AUDIO_SIZE

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize OpenAI client
client = OpenAI(api_key=OPENAI_API_KEY)

def validate_audio_file(file: FileStorage) -> tuple[bool, Optional[str]]:
    """
    Validate audio file before transcription.
    Returns (is_valid, error_message)
    """
    if not file:
        return False, "No file provided"
    
    # Check file extension
    filename = file.filename
    if not filename:
        return False, "No filename provided"
    
    file_ext = os.path.splitext(filename)[1].lower()
    if file_ext not in ALLOWED_AUDIO_EXTENSIONS:
        return False, f"Invalid file type. Allowed types: {', '.join(ALLOWED_AUDIO_EXTENSIONS)}"
    
    # Check file size
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)  # Reset file pointer
    
    if file_size > MAX_AUDIO_SIZE:
        return False, f"File too large. Maximum size: {MAX_AUDIO_SIZE / (1024*1024)}MB"
    
    return True, None

def transcribe_audio(file: FileStorage) -> str:
    """
    Transcribe audio file using OpenAI Whisper API.
    Uses the new OpenAI client API.
    """
    try:
        # Validate file
        is_valid, error_msg = validate_audio_file(file)
        if not is_valid:
            logger.error(f"Audio validation failed: {error_msg}")
            return f"Error: {error_msg}"
        
        # Reset file pointer
        file.seek(0)
        
        # Transcribe using the new API
        response = client.audio.transcriptions.create(
            model=WHISPER_MODEL,
            file=file,
            response_format="text"
        )
        
        logger.info(f"Successfully transcribed audio file: {file.filename}")
        return response
        
    except Exception as e:
        logger.error(f"Error transcribing audio: {str(e)}")
        return f"Error transcribing audio: {str(e)}"


def transcribe_audio_with_timestamps(file: FileStorage) -> dict:
    """
    Transcribe audio file with timestamps.
    Returns detailed transcription with word-level timestamps.
    """
    try:
        # Validate file
        is_valid, error_msg = validate_audio_file(file)
        if not is_valid:
            logger.error(f"Audio validation failed: {error_msg}")
            return {"error": error_msg}

        # Reset file pointer to beginning
        file.seek(0)
        
        # Log file details for debugging
        logger.info(f"Received audio file '{file.filename}' with content type: {file.content_type}")
        
        # Read the audio bytes
        audio_bytes = file.read()
        logger.info(f"Audio file size: {len(audio_bytes)} bytes")
        
        # Reset file pointer again after reading
        file.seek(0)
        
        # Get the actual file extension from filename or content type
        original_filename = file.filename or "recording"
        file_extension = original_filename.split('.')[-1].lower() if '.' in original_filename else 'wav'
        
        # Map content type to proper extension if filename extension doesn't match
        content_type_mapping = {
            'audio/webm': 'webm',
            'audio/wav': 'wav',
            'audio/mp3': 'mp3',
            'audio/mpeg': 'mp3',
            'audio/ogg': 'ogg',
            'audio/flac': 'flac',
            'audio/mp4': 'mp4',
            'audio/m4a': 'm4a'
        }
        
        if file.content_type in content_type_mapping:
            proper_extension = content_type_mapping[file.content_type]
            if file_extension != proper_extension:
                logger.warning(f"File extension '{file_extension}' doesn't match content type '{file.content_type}'. Using '{proper_extension}'")
                file_extension = proper_extension
                # Create a proper filename for Whisper
                proper_filename = f"recording.{proper_extension}"
            else:
                proper_filename = original_filename
        else:
            proper_filename = original_filename
        
        logger.info(f"Using filename for Whisper: {proper_filename}")
        
        # Transcribe with verbose JSON format
        # Pass the proper filename and audio bytes
        response = client.audio.transcriptions.create(
            model=WHISPER_MODEL,
            file=(proper_filename, audio_bytes),
            response_format="verbose_json",
            timestamp_granularities=["word", "segment"]
        )

        logger.info(f"Successfully transcribed audio with timestamps: {proper_filename}")
        result = response.model_dump()
        
        # Log some basic info about the transcription for debugging
        logger.info(f"Transcription result - segments: {len(result.get('segments', []))}, "
                   f"words: {len(result.get('words', []))}, "
                   f"text length: {len(result.get('text', ''))}")
        
        return result

    except Exception as e:
        logger.error(f"Error transcribing audio with timestamps: {str(e)}")
        # Log more details about the error for debugging
        logger.error(f"Error type: {type(e).__name__}")
        if hasattr(e, 'response'):
            logger.error(f"API response: {getattr(e.response, 'text', 'No response text')}")
        return {"error": str(e)}
