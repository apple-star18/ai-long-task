"""
Model ensemble for LLMs
"""

# Import standard library modules
import asyncio # For asynchronous operations
import logging # For logging
import random # For weighted random sampling
from typing import Dict, List, Optional, Tuple # For type hinting

# Import local modules
from longhorizon.llm.base import LLMInterface # Abstract base class for LLMs
from longhorizon.llm.openai import OpenAILLM # Default LLM implementation
from longhorizon.config import LLMModelConfig # Configuration dataclass for a model

# Initialize module logger
logger = logging.getLogger(__name__)


class LLMEnsemble:
    """
    Manages an ensemble of Language Models, allowing for weighted sampling and parallel generation.
    """

    def __init__(self, models_cfg: List[LLMModelConfig]):
        """
        Initializes the LLM ensemble from a list of model configurations.

        Args:
            models_cfg: A list of LLMModelConfig objects, each defining a model in the ensemble.
        """
        self.models_cfg = models_cfg

        # Initialize LLM client for each model configuration
        self.models = [
            # Use custom client initializer if provided in the config, otherwise default to OpenAILLM
            model_cfg.init_client(model_cfg) if model_cfg.init_client else OpenAILLM(model_cfg)
            for model_cfg in models_cfg
        ]

        # Extract and normalize model weights so they sum to 1
        self.weights = [model.weight for model in models_cfg]
        total = sum(self.weights)
        # Normalize each weight by dividing by the total sum
        self.weights = [w / total for w in self.weights]

        # Set up a dedicated random state for deterministic model selection
        self.random_state = random.Random()
        # Initialize with a seed from the first model's config if available
        # This makes the sequence of sampled models reproducible
        if (
            models_cfg
            and hasattr(models_cfg[0], "random_seed")
            and models_cfg[0].random_seed is not None
        ):
            self.random_state.seed(models_cfg[0].random_seed)
            logger.debug(
                f"LLMEnsemble: Set random seed to {models_cfg[0].random_seed} for deterministic model selection"
            )

        # Log the initialized ensemble configuration, but only if it's a multi-model ensemble
        # or if it's the first time an ensemble is logged (to avoid clutter)
        if len(models_cfg) > 1 or not hasattr(logger, "_ensemble_logged"):
            logger.info(
                f"Initialized LLM ensemble with models: "
                + ", ".join(
                    f"{model.name} (weight: {weight:.2f})"
                    for model, weight in zip(models_cfg, self.weights)
                )
            )
            # Set a flag on the logger to prevent re-logging for single-model ensembles
            logger._ensemble_logged = True

    async def generate(self, prompt: str, **kwargs) -> str:
        """Generate text using a randomly selected model based on weights"""
        # Sample one model from the ensemble according to its weight
        model = self._sample_model()
        # Delegate the generation call to the selected model
        return await model.generate(prompt, **kwargs)

    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:
        """Generate text using a system message and conversational context"""
        # Sample one model from the ensemble
        model = self._sample_model()
        # Delegate the context-aware generation call
        return await model.generate_with_context(system_message, messages, **kwargs)

    def _sample_model(self) -> LLMInterface:
        """Sample a model from the ensemble based on weights"""
        # Use weighted random choice to select an index
        index = self.random_state.choices(range(len(self.models)), weights=self.weights, k=1)[0]
        # Get the model at the selected index
        sampled_model = self.models[index]
        # Log which model was chosen for this call
        logger.info(f"Sampled model: {vars(sampled_model)['model']}")
        return sampled_model

    async def generate_multiple(self, prompt: str, n: int, **kwargs) -> List[str]:
        """Generate multiple texts in parallel from the same prompt"""
        # Create a list of 'n' asynchronous generation tasks
        tasks = [self.generate(prompt, **kwargs) for _ in range(n)]
        # Run all tasks concurrently and wait for them to complete
        return await asyncio.gather(*tasks)

    async def parallel_generate(self, prompts: List[str], **kwargs) -> List[str]:
        """Generate responses for multiple different prompts in parallel"""
        # Create a list of asynchronous generation tasks, one for each prompt
        tasks = [self.generate(prompt, **kwargs) for prompt in prompts]
        # Run all tasks concurrently
        return await asyncio.gather(*tasks)

    async def generate_all_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> List[str]: # Corrected return type hint from str to List[str]
        """Generate text using all available models and return a list of their responses"""
        responses = []
        # Iterate through every model in the ensemble
        for model in self.models:
            # Await the response from each model and append it to the list
            responses.append(await model.generate_with_context(system_message, messages, **kwargs))
        return responses