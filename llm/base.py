"""
Base LLM interface for LongHorizon
"""

# Import ABC (Abstract Base Class) and abstractmethod to define an interface
from abc import ABC, abstractmethod
# Import typing for type hints to improve code clarity
from typing import Any, Dict, List, Optional


class LLMInterface(ABC):
    """Abstract base class for LLM interfaces"""

    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> str:
        """
        Generate text from a single prompt string.
        This is typically for completion-style models.

        Args:
            prompt (str): The input text prompt.
            **kwargs: Additional keyword arguments for the LLM API.

        Returns:
            str: The generated text.
        """
        # This method must be implemented by any concrete subclass.
        pass

    @abstractmethod
    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:
        """
        Generate text using a system message and a list of conversational messages.
        This is for chat-based models that support roles (system, user, assistant).

        Args:
            system_message (str): The initial instruction or persona for the model.
            messages (List[Dict[str, str]]): A list of message dictionaries,
                                             each with 'role' and 'content' keys.
            **kwargs: Additional keyword arguments for the LLM API.

        Returns:
            str: The generated text from the assistant.
        """
        # This method must also be implemented by any concrete subclass.
        pass