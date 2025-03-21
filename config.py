"""
Configuration handling for LongHorizon
"""

# Import standard library modules
import os # For environment variable access
import re # For regular expressions (parsing env vars and diff patterns)
from dataclasses import asdict, dataclass, field # For creating structured config objects
from pathlib import Path # For object-oriented path handling
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Union # For type hinting

# Import third-party libraries
import dacite # For converting dictionaries to dataclasses
import yaml # For loading YAML config files

# Conditional import for type checking to avoid circular dependencies
if TYPE_CHECKING:
    from longhorizon.llm.base import LLMInterface


# Regex pattern to match environment variable syntax like ${VAR_NAME}
_ENV_VAR_PATTERN = re.compile(r"^\$\{([^}]+)\}$")  # ${VAR}


def _resolve_env_var(value: Optional[str]) -> Optional[str]:
    """
    Resolve ${VAR} environment variable reference in a string value.
    The pattern must match the entire string (e.g., "${OPENAI_API_KEY}"),
    not be embedded within other text.

    Args:
        value: The string value that may contain ${VAR} syntax.

    Returns:
        The resolved environment variable value, or the original value if it doesn't match the pattern.

    Raises:
        ValueError: If the environment variable is referenced but not set.
    """
    if value is None:
        return None

    match = _ENV_VAR_PATTERN.match(value)
    if not match:
        return value

    var_name = match.group(1)
    env_value = os.environ.get(var_name)
    if env_value is None:
        raise ValueError(f"Environment variable {var_name} is not set")
    return env_value


@dataclass
class BrowserUseConfig:
    """Configuration for Browser Use (Research Agent)"""
    enabled: bool = False
    headless: bool = True
    model: str = "gpt-4o"  # Model used for navigation and summarization logic
    search_depth: int = 2  # How many pages to visit per query
    
    # Safety and limits
    allowed_domains: Optional[List[str]] = None # Restrict browsing to specific domains
    max_actions: int = 20 # Limit the number of actions the agent can take


@dataclass
class ComputerUseConfig:
    """Configuration for OpenAI Computer Use (Visual Evaluator)"""
    enabled: bool = False
    model: str = "gpt-4o" # Updated model to a more common multimodal model
    display_width: int = 1024
    display_height: int = 768
    screenshot_delay: float = 2.0  # Time to wait for UI to render before taking a screenshot
    
    # Sampling settings for the multimodal model
    temperature: float = 0.1
    max_tokens: int = 2048


@dataclass
class LLMModelConfig:
    """Configuration for a single LLM model within an ensemble."""

    # API configuration
    api_base: str = None
    api_key: Optional[str] = None
    name: str = None

    # Custom LLM client initialization function (optional)
    init_client: Optional[Callable] = None

    # Weight for this model in the ensemble (used for sampling)
    weight: float = 1.0

    # Generation parameters
    system_message: Optional[str] = None
    temperature: float = None
    top_p: float = None
    max_tokens: int = None

    # Request parameters
    timeout: int = None
    retries: int = None
    retry_delay: int = None

    # Reproducibility
    random_seed: Optional[int] = None

    # Reasoning parameters (for specific models)
    reasoning_effort: Optional[str] = None

    def __post_init__(self):
        """Post-initialization to resolve ${VAR} env var references in api_key."""
        self.api_key = _resolve_env_var(self.api_key)


@dataclass
class LLMConfig(LLMModelConfig):
    """Configuration for the overall LLM setup, including ensembles."""

    # Default API configuration (can be overridden by individual models)
    api_base: str = "https://api.openai.com/v1"

    # Default generation parameters
    system_message: Optional[str] = "system_message"
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 4096

    # Default request parameters
    timeout: int = 60
    retries: int = 3
    retry_delay: int = 5

    # N-model configuration for the evolution LLM ensemble
    models: List[LLMModelConfig] = field(default_factory=list)

    # N-model configuration for the evaluator LLM ensemble
    evaluator_models: List[LLMModelConfig] = field(default_factory=lambda: [])

    # Backward compatibility for simpler two-model setups
    primary_model: str = None
    primary_model_weight: float = None
    secondary_model: str = None
    secondary_model_weight: float = None

    # Reasoning parameters (inherited from LLMModelConfig but can be overridden at this level)
    reasoning_effort: Optional[str] = None

    def __post_init__(self):
        """Post-initialization to set up model configurations and handle backward compatibility."""
        super().__post_init__()  # Resolve ${VAR} in api_key at the LLMConfig level

        # Handle backward compatibility for primary_model/secondary_model settings
        if self.primary_model:
            primary_model = LLMModelConfig(
                name=self.primary_model, weight=self.primary_model_weight or 1.0
            )
            self.models.append(primary_model)

        if self.secondary_model:
            # Create secondary model only if weight is specified and > 0, or if not specified (defaults to 0.2)
            if self.secondary_model_weight is None or self.secondary_model_weight > 0:
                secondary_model = LLMModelConfig(
                    name=self.secondary_model,
                    weight=(
                        self.secondary_model_weight
                        if self.secondary_model_weight is not None
                        else 0.2
                    ),
                )
                self.models.append(secondary_model)

        # Validate that at least one model is configured if any model-related settings are present
        if (
            self.primary_model
            or self.secondary_model
            or self.primary_model_weight
            or self.secondary_model_weight
        ) and not self.models:
            raise ValueError(
                "No LLM models configured. Please specify 'models' array or "
                "'primary_model' in your configuration."
            )

        # If no evaluator models are defined, use the same models as for evolution
        if not self.evaluator_models:
            self.evaluator_models = self.models.copy()

        # Update all individual models with shared configuration values (api_base, etc.)
        shared_config = {
            "api_base": self.api_base,
            "api_key": self.api_key,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "retries": self.retries,
            "retry_delay": self.retry_delay,
            "random_seed": self.random_seed,
            "reasoning_effort": self.reasoning_effort,
        }
        self.update_model_params(shared_config)

    def update_model_params(self, args: Dict[str, Any], overwrite: bool = False) -> None:
        """Update parameters for all models in both evolution and evaluator ensembles."""
        for model in self.models + self.evaluator_models:
            for key, value in args.items():
                # Only set the attribute if overwrite is True or if the attribute is not already set on the model
                if overwrite or getattr(model, key, None) is None:
                    setattr(model, key, value)

    def rebuild_models(self) -> None:
        """Rebuild the models list, typically after CLI overrides change primary/secondary model fields."""
        # Clear existing models lists
        self.models = []
        self.evaluator_models = []

        # Re-run the same model generation logic from __post_init__
        if self.primary_model:
            primary_model = LLMModelConfig(
                name=self.primary_model, weight=self.primary_model_weight or 1.0
            )
            self.models.append(primary_model)

        if self.secondary_model:
            if self.secondary_model_weight is None or self.secondary_model_weight > 0:
                secondary_model = LLMModelConfig(
                    name=self.secondary_model,
                    weight=(
                        self.secondary_model_weight
                        if self.secondary_model_weight is not None
                        else 0.2
                    ),
                )
                self.models.append(secondary_model)

        # Default evaluator models to evolution models if not specified
        if not self.evaluator_models:
            self.evaluator_models = self.models.copy()

        # Re-apply shared configuration values to the newly rebuilt models
        shared_config = {
            "api_base": self.api_base,
            "api_key": self.api_key,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "retries": self.retries,
            "retry_delay": self.retry_delay,
            "random_seed": self.random_seed,
            "reasoning_effort": self.reasoning_effort,
        }
        self.update_model_params(shared_config)


@dataclass
class PromptConfig:
    """Configuration for prompt generation"""

    template_dir: Optional[str] = None
    system_message: str = "system_message"
    evaluator_system_message: str = "evaluator_system_message"

    # Number of example programs to include in the prompt
    num_top_programs: int = 3
    num_diverse_programs: int = 2

    # Template stochasticity for varying prompts
    use_template_stochasticity: bool = True
    template_variations: Dict[str, List[str]] = field(default_factory=dict)

    # Meta-prompting (not currently implemented)
    use_meta_prompting: bool = False
    meta_prompt_weight: float = 0.1

    # Artifact rendering settings for including evaluation outputs in prompts
    include_artifacts: bool = True
    max_artifact_bytes: int = 20 * 1024  # 20KB limit in prompt
    artifact_security_filter: bool = True

    # Feature extraction and program labeling for prompt context
    suggest_simplification_after_chars: Optional[int] = 500
    include_changes_under_chars: Optional[int] = 100
    concise_implementation_max_lines: Optional[int] = 10
    comprehensive_implementation_min_lines: Optional[int] = 50

    # Backward compatibility - deprecated
    code_length_threshold: Optional[int] = None


@dataclass
class DatabaseConfig:
    """Configuration for the program database"""

    db_path: Optional[str] = None
    in_memory: bool = True
    log_prompts: bool = True

    # Evolutionary parameters
    population_size: int = 1000
    archive_size: int = 100
    num_islands: int = 5

    # Selection parameters
    elite_selection_ratio: float = 0.1
    exploration_ratio: float = 0.2
    exploitation_ratio: float = 0.7
    diversity_metric: str = "edit_distance"

    # Feature map dimensions for MAP-Elites
    feature_dimensions: List[str] = field(default_factory=lambda: ["complexity", "diversity"])
    feature_bins: Union[int, Dict[str, int]] = 10
    diversity_reference_size: int = 20

    # Migration parameters for island-based evolution
    migration_interval: int = 50
    migration_rate: float = 0.1

    random_seed: Optional[int] = 42

    # Artifact storage
    artifacts_base_path: Optional[str] = None
    artifact_size_threshold: int = 32 * 1024
    cleanup_old_artifacts: bool = True
    artifact_retention_days: int = 30

    # Novelty detection settings
    novelty_llm: Optional["LLMInterface"] = None
    embedding_model: Optional[str] = None
    similarity_threshold: float = 0.99


@dataclass
class EvaluatorConfig:
    """Configuration for program evaluation"""

    timeout: int = 300
    max_retries: int = 3
    memory_limit_mb: Optional[int] = None # Not implemented
    cpu_limit: Optional[float] = None # Not implemented

    # Evaluation strategies
    cascade_evaluation: bool = True
    cascade_thresholds: List[float] = field(default_factory=lambda: [0.5, 0.75, 0.9])

    parallel_evaluations: int = 1
    distributed: bool = False # Not implemented

    # LLM-based feedback
    use_llm_feedback: bool = False
    llm_feedback_weight: float = 0.1

    # Artifact handling
    enable_artifacts: bool = True
    max_artifact_storage: int = 100 * 1024 * 1024


@dataclass
class EvolutionTraceConfig:
    """Configuration for evolution trace logging"""

    enabled: bool = False
    format: str = "jsonl"
    include_code: bool = False
    include_prompts: bool = True
    output_path: Optional[str] = None
    buffer_size: int = 10
    compress: bool = False


@dataclass
class Config:
    """Master configuration for LongHorizon"""

    # General settings
    max_iterations: int = 10000
    checkpoint_interval: int = 100
    log_level: str = "INFO"
    log_dir: Optional[str] = None
    random_seed: Optional[int] = 42
    language: str = None
    file_suffix: str = ".py"

    # Component configurations
    llm: LLMConfig = field(default_factory=LLMConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    evaluator: EvaluatorConfig = field(default_factory=EvaluatorConfig)
    evolution_trace: EvolutionTraceConfig = field(default_factory=EvolutionTraceConfig)

    # New capability configs
    browser_use: BrowserUseConfig = field(default_factory=BrowserUseConfig)
    computer_use: ComputerUseConfig = field(default_factory=ComputerUseConfig)

    # Evolution settings
    diff_based_evolution: bool = True
    max_code_length: int = 10000
    diff_pattern: str = r"<<<<<<< SEARCH\n(.*?)=======\n(.*?)>>>>>>> REPLACE"

    # Early stopping settings
    early_stopping_patience: Optional[int] = None
    convergence_threshold: float = 0.001
    early_stopping_metric: str = "combined_score"

    # Parallel controller settings
    max_tasks_per_child: Optional[int] = None

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Config":
        """Load configuration from a YAML file."""
        with open(path, "r") as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """Create a Config object from a dictionary."""
        # Validate regex pattern before creating the object
        if "diff_pattern" in config_dict:
            try:
                re.compile(config_dict["diff_pattern"])
            except re.error as e:
                raise ValueError(f"Invalid regex pattern in diff_pattern: {e}")

        # Use dacite to convert the dictionary to a nested dataclass structure
        config: Config = dacite.from_dict(
            data_class=cls,
            data=config_dict,
            config=dacite.Config(cast=[List, Union], forward_references={"LLMInterface": Any}),
        )

        # Propagate top-level random seed to database if not set there
        if config.database.random_seed is None and config.random_seed is not None:
            config.database.random_seed = config.random_seed

        return config

    def to_dict(self) -> Dict[str, Any]:
        """Convert the Config object back to a dictionary."""
        return asdict(self)

    def to_yaml(self, path: Union[str, Path]) -> None:
        """Save the current configuration to a YAML file."""
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)


def load_config(config_path: Optional[Union[str, Path]] = None) -> Config:
    """Load configuration from a YAML file, or create a default config."""
    if config_path and os.path.exists(config_path):
        # If a path is provided and the file exists, load from YAML
        config = Config.from_yaml(config_path)
    else:
        # Otherwise, create a default Config object
        config = Config()

        # Try to populate API key and base URL from environment variables as a fallback
        api_key = os.environ.get("OPENAI_API_KEY")
        api_base = os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1")

        config.llm.update_model_params({"api_key": api_key, "api_base": api_base})

    # Ensure the system message from the prompt config is available to individual models,
    # in case it's not provided directly by the prompt sampler during a call.
    config.llm.update_model_params({"system_message": config.prompt.system_message})

    return config