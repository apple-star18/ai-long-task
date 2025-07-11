"""
Adapted from SakanaAI/ShinkaEvolve (Apache-2.0 License)
Original source: https://github.com/SakanaAI/ShinkaEvolve/blob/main/shinka/llm/embedding.py

This module provides a client for interacting with OpenAI and Azure
embedding models to generate vector representations of code.
"""

# Import os to access environment variables for API keys and endpoints
import os
# Import the openai library to interact with OpenAI and Azure APIs
import openai
# Import typing for type hinting
from typing import Union, List
# Import logging for recording events and errors
import logging

# Initialize a logger for this module
logger = logging.getLogger(__name__)

# A constant for one million, used for cost calculations (e.g., cost per 1M tokens)
M = 1_000_000

# A list of supported standard OpenAI embedding models
OPENAI_EMBEDDING_MODELS = [
    "text-embedding-3-small",
    "text-embedding-3-large",
]

# A list of supported Azure-specific embedding model names
AZURE_EMBEDDING_MODELS = [
    "azure-text-embedding-3-small",
    "azure-text-embedding-3-large",
]

# A dictionary mapping OpenAI models to their cost per million tokens
OPENAI_EMBEDDING_COSTS = {
    "text-embedding-3-small": 0.02 / M,
    "text-embedding-3-large": 0.13 / M,
}


class EmbeddingClient:
    """
    A client class to handle requests to embedding models from OpenAI or Azure.
    """
    def __init__(self, model_name: str = "text-embedding-3-small"):
        """
        Initialize the EmbeddingClient.

        Args:
            model_name (str): The embedding model name to use (e.g., 'text-embedding-3-small').
        """
        # Get the appropriate API client and model name based on the provided model_name
        self.client, self.model = self._get_client_model(model_name)

    def _get_client_model(self, model_name: str) -> tuple[openai.OpenAI, str]:
        """
        Initializes and returns the correct OpenAI or AzureOpenAI client and model name.
        """
        # Check if the model is a standard OpenAI model
        if model_name in OPENAI_EMBEDDING_MODELS:
            # Use a specific embedding API key if set, otherwise fall back to the general OPENAI_API_KEY
            # This allows using different services for generation vs. embeddings (e.g., OpenRouter vs OpenAI).
            embedding_api_key = os.getenv("OPENAI_EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
            # Instantiate the standard OpenAI client
            client = openai.OpenAI(api_key=embedding_api_key)
            # The model name to use in API calls is the one provided
            model_to_use = model_name
        # Check if the model is an Azure model
        elif model_name in AZURE_EMBEDDING_MODELS:
            # Get rid of the 'azure-' prefix to get the actual deployment name
            model_to_use = model_name.split("azure-")[-1]
            # Instantiate the Azure OpenAI client using Azure-specific environment variables
            client = openai.AzureOpenAI(
                api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                api_version=os.getenv("AZURE_API_VERSION"),
                azure_endpoint=os.getenv("AZURE_API_ENDPOINT"),
            )
        else:
            # If the model name is not in the supported lists, raise an error
            raise ValueError(f"Invalid embedding model: {model_name}")

        # Return the configured client and the model name for API calls
        return client, model_to_use

    def get_embedding(self, code: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """
        Computes the text embedding for a code string or a list of code strings.

        Args:
            code (Union[str, List[str]]): The code as a single string or a list of strings.

        Returns:
            Union[List[float], List[List[float]]]: An embedding vector for a single code string,
                                                   or a list of embedding vectors for a list of code strings.
                                                   Returns empty lists on error.
        """
        # Check if the input is a single string
        if isinstance(code, str):
            # Wrap it in a list to use the batch API
            code = [code]
            # Set a flag to know we should return a single embedding vector
            single_code = True
        else:
            # The input is already a list
            single_code = False
        
        try:
            # Make the API call to the embeddings endpoint
            response = self.client.embeddings.create(
                model=self.model,        # The name of the model to use
                input=code,              # The list of strings to embed
                encoding_format="float"  # Specify the embedding format
            )
            # Extract the embedding data from the API response
            if single_code:
                # If the original input was a single string, return the first (and only) embedding
                return response.data[0].embedding
            else:
                # If the original input was a list, return a list of all embeddings
                return [d.embedding for d in response.data]
        except Exception as e:
            # If any error occurs during the API call
            logger.info(f"Error getting embedding: {e}")
            # The return values here `([], 0.0)` and `([[]], 0.0)` do not match the type hint.
            # Commenting the code as provided by the user.
            if single_code:
                # Return a tuple with an empty list and zero (as per original code)
                return [], 0.0
            else:
                # Return a tuple with a list containing an empty list and zero (as per original code)
                return [[]], 0.0