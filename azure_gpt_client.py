import os
from typing import Optional, List, Dict
import logging
from openai import AzureOpenAI

logger = logging.getLogger(__name__)

class AzureGPTClient:
    """
    Client for interacting with Azure OpenAI GPT models.
    """
    
    def __init__(self, api_key: Optional[str] = None, endpoint: Optional[str] = None, 
                 deployment_name: Optional[str] = None, api_version: Optional[str] = None):
        """
        Initialize Azure OpenAI client.
        
        Args:
            api_key: Azure OpenAI API key (or from AZURE_OPENAI_API_KEY env var)
            endpoint: Azure OpenAI endpoint URL (or from AZURE_OPENAI_ENDPOINT env var)
            deployment_name: Deployment name (or from AZURE_OPENAI_DEPLOYMENT_NAME env var)
            api_version: API version (or from AZURE_OPENAI_API_VERSION env var)
        """
        self.api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY")
        self.endpoint = endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        self.deployment_name = deployment_name or os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini")
        self.api_version = api_version or os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
        
        if not self.api_key:
            raise ValueError("Azure OpenAI API key is required. Set AZURE_OPENAI_API_KEY environment variable.")
        if not self.endpoint:
            raise ValueError("Azure OpenAI endpoint is required. Set AZURE_OPENAI_ENDPOINT environment variable.")
        
        # Initialize Azure OpenAI client
        self.client = AzureOpenAI(
            api_key=self.api_key,
            api_version=self.api_version,
            azure_endpoint=self.endpoint
        )
        
        logger.info("Azure OpenAI client initialized successfully")
    
    def chat(self, user_message: str, transcription_context: str, conversation_history: Optional[List[Dict]] = None) -> str:
        """
        Send a message to GPT with transcription context.
        
        Args:
            user_message: User's question/message
            transcription_context: The transcribed text to provide context
            conversation_history: Previous conversation messages (optional)
            
        Returns:
            GPT's response text
        """
        try:
            # System prompt that instructs GPT to answer questions about the transcription
            system_prompt = """You are a helpful assistant that answers questions about transcribed audio content. 
Use the provided transcription text to answer questions accurately and comprehensively. 
If the question cannot be answered from the transcription, politely say so.
Be concise but thorough in your responses."""
            
            # Build messages
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "system", "content": f"Here is the transcription you should reference:\n\n{transcription_context}"}
            ]
            
            # Add conversation history if provided (excluding system messages)
            if conversation_history:
                # Filter out system messages from history
                user_assistant_history = [msg for msg in conversation_history if msg["role"] in ["user", "assistant"]]
                messages.extend(user_assistant_history)
            
            # Add current user message
            messages.append({"role": "user", "content": user_message})
            
            # Call Azure OpenAI
            response = self.client.chat.completions.create(
                model=self.deployment_name,
                messages=messages,
                temperature=0.7,
                max_tokens=1000
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Error calling Azure OpenAI: {str(e)}", exc_info=True)
            raise

