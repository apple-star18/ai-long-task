"""
Main controller for LongHorizon
"""

# Import standard asyncio library for asynchronous programming
import asyncio
# Import logging for tracking events and errors
import logging
# Import os for operating system dependent functionality (paths, directories)
import os
# Import signal to handle system signals like SIGINT (Ctrl+C)
import signal
# Import time for timestamping and timing operations
import time
# Import uuid for generating unique identifiers
import uuid
# Import Path for object-oriented filesystem paths
from pathlib import Path
# Import typing for type hinting to improve code readability and IDE support
from typing import Any, Dict, List, Optional, Union

# Import configuration management classes
from longhorizon.config import Config, load_config
# Import database classes for storing program iterations
from longhorizon.data.database import Program, ProgramDatabase
# Import the evaluator class for assessing program performance
from longhorizon.evaluation.evaluator import Evaluator
# Import the evolution tracer for logging lineage and changes
from longhorizon.data.evolution_trace import EvolutionTracer
# Import the LLM ensemble to manage multiple language models
from longhorizon.llm.ensemble import LLMEnsemble
# Import the parallel process controller for executing evolutions concurrently
from longhorizon.core.process_parallel import ProcessParallelController
# Import the prompt sampler for generating prompts dynamically
from longhorizon.prompts.sampler import PromptSampler
# Import utility to detect code language
from longhorizon.utils.code_utils import extract_code_language
# Import utilities for safe string formatting of metrics and improvements
from longhorizon.utils.format_utils import format_improvement_safe, format_metrics_safe
# Import the Researcher class for web-based context gathering
from longhorizon.core.researcher import Researcher

# Initialize a logger for this module
logger = logging.getLogger(__name__)


def _format_metrics(metrics: Dict[str, Any]) -> str:
    """Safely format metrics, handling both numeric and string values"""
    # Initialize a list to hold formatted string parts
    formatted_parts = []
    # Iterate through each key-value pair in the metrics dictionary
    for name, value in metrics.items():
        # Check if the value is a number (int or float) but not a boolean
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                # Attempt to format numbers with 4 decimal places
                formatted_parts.append(f"{name}={value:.4f}")
            except (ValueError, TypeError):
                # Fallback to standard string representation if formatting fails
                formatted_parts.append(f"{name}={value}")
        else:
            # Format non-numeric values directly as strings
            formatted_parts.append(f"{name}={value}")
    # Join all parts with commas and return the result
    return ", ".join(formatted_parts)


def _format_improvement(improvement: Dict[str, Any]) -> str:
    """Safely format improvement metrics"""
    # Initialize a list to hold formatted string parts
    formatted_parts = []
    # Iterate through each metric name and difference value
    for name, diff in improvement.items():
        # Check if the difference is a number but not a boolean
        if isinstance(diff, (int, float)) and not isinstance(diff, bool):
            try:
                # Attempt to format with a sign (+/-) and 4 decimal places
                formatted_parts.append(f"{name}={diff:+.4f}")
            except (ValueError, TypeError):
                # Fallback to standard string representation if formatting fails
                formatted_parts.append(f"{name}={diff}")
        else:
            # Format non-numeric differences directly
            formatted_parts.append(f"{name}={diff}")
    # Join all parts with commas and return the result
    return ", ".join(formatted_parts)


class LongHorizon:
    """
    Main controller for LongHorizon

    Orchestrates the evolution process, coordinating between the prompt sampler,
    LLM ensemble, evaluator, and program database.

    Features:
    - Tracks the absolute best program across evolution steps
    - Ensures the best solution is not lost during the MAP-Elites process
    - Always includes the best program in the selection process for inspiration
    - Maintains detailed logs and metadata about improvements
    """

    def __init__(
        self,
        initial_program_path: str,
        evaluation_file: str,
        config: Config,
        output_dir: Optional[str] = None,
    ):
        # Store the configuration object
        self.config = config

        # Set up output directory: use provided one or create 'longhorizon_output' next to source
        self.output_dir = output_dir or os.path.join(
            os.path.dirname(initial_program_path), "longhorizon_output"
        )
        # Create the directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)

        # Set up logging configuration
        self._setup_logging()

        # Set random seed for reproducibility if specified in the config
        if self.config.random_seed is not None:
            # Import hashing and random libraries specifically for seeding logic
            import hashlib
            import random
            import numpy as np

            # Set global random seeds for Python's random and NumPy
            random.seed(self.config.random_seed)
            np.random.seed(self.config.random_seed)

            # Create hash-based seeds for different components to ensure determinism across modules
            base_seed = str(self.config.random_seed).encode("utf-8")
            # Generate a specific seed for LLM usage derived from the base seed
            llm_seed = int(hashlib.md5(base_seed + b"llm").hexdigest()[:8], 16) % (2**31)

            # Propagate the derived seed to the main LLM configuration
            self.config.llm.random_seed = llm_seed
            # Propagate seed to each individual model configuration in the ensemble
            for model_cfg in self.config.llm.models:
                if not hasattr(model_cfg, "random_seed") or model_cfg.random_seed is None:
                    model_cfg.random_seed = llm_seed
            # Propagate seed to evaluator model configurations
            for model_cfg in self.config.llm.evaluator_models:
                if not hasattr(model_cfg, "random_seed") or model_cfg.random_seed is None:
                    model_cfg.random_seed = llm_seed

            # Log that seeding was successful
            logger.info(f"Set random seed to {self.config.random_seed} for reproducibility")
            logger.debug(f"Generated LLM seed: {llm_seed}")

        # Store the path to the initial program
        self.initial_program_path = initial_program_path
        # Load the content of the initial program
        self.initial_program_code = self._load_initial_program()
        # If language is not configured, try to detect it from the code
        if not self.config.language:
            self.config.language = extract_code_language(self.initial_program_code)

        # Extract file extension from initial program path
        self.file_extension = os.path.splitext(initial_program_path)[1]
        # Handle case where no extension exists
        if not self.file_extension:
            # Default to .py if no extension found
            self.file_extension = ".py"
        else:
            # Ensure the extension starts with a dot
            if not self.file_extension.startswith("."):
                self.file_extension = f".{self.file_extension}"

        # Set the file_suffix in config (prioritizing existing config or falling back to extension)
        if not hasattr(self.config, "file_suffix") or self.config.file_suffix == ".py":
            self.config.file_suffix = self.file_extension

        # Initialize the LLM Ensemble for generation
        self.llm_ensemble = LLMEnsemble(self.config.llm.models)
        # Initialize the LLM Ensemble for evaluation
        self.llm_evaluator_ensemble = LLMEnsemble(self.config.llm.evaluator_models)

        # Initialize the prompt sampler for generation prompts
        self.prompt_sampler = PromptSampler(self.config.prompt)
        # Initialize the prompt sampler for evaluator prompts
        self.evaluator_prompt_sampler = PromptSampler(self.config.prompt)
        # Configure the evaluator prompt sampler to use evaluator-specific templates
        self.evaluator_prompt_sampler.set_templates("evaluator_system_message")

        # Pass random seed to database configuration if specified
        if self.config.random_seed is not None:
            self.config.database.random_seed = self.config.random_seed

        # Assign the LLM ensemble to the database config for novelty calculation
        self.config.database.novelty_llm = self.llm_ensemble
        # Initialize the Program Database
        self.database = ProgramDatabase(self.config.database)
        
        # (+) Initialize Researcher with browser use configuration
        self.researcher = Researcher(self.config.browser_use)

        # Initialize the Evaluator component
        self.evaluator = Evaluator(
            self.config.evaluator,
            evaluation_file,
            self.llm_evaluator_ensemble,
            self.evaluator_prompt_sampler,
            database=self.database,
            suffix=Path(self.initial_program_path).suffix,
            # (+) Pass computer use config implicitly via config object for UI interaction
            computer_use_config=self.config.computer_use
        )
        # Store the evaluation file path
        self.evaluation_file = evaluation_file

        # Log successful initialization
        logger.info(f"Initialized LongHorizon with {initial_program_path}")

        # Initialize evolution tracer if enabled in config
        if self.config.evolution_trace.enabled:
            # Determine output path for the trace file
            trace_output_path = self.config.evolution_trace.output_path
            if not trace_output_path:
                # Default to output_dir/evolution_trace.{format} if no path provided
                trace_output_path = os.path.join(
                    self.output_dir, f"evolution_trace.{self.config.evolution_trace.format}"
                )

            # Create the EvolutionTracer instance
            self.evolution_tracer = EvolutionTracer(
                output_path=trace_output_path,
                format=self.config.evolution_trace.format,
                include_code=self.config.evolution_trace.include_code,
                include_prompts=self.config.evolution_trace.include_prompts,
                enabled=True,
                buffer_size=self.config.evolution_trace.buffer_size,
                compress=self.config.evolution_trace.compress,
            )
            logger.info(f"Evolution tracing enabled: {trace_output_path}")
        else:
            # Set to None if tracing is disabled
            self.evolution_tracer = None

        # Initialize improved parallel processing components (placeholder, set in run())
        self.parallel_controller = None

    def _setup_logging(self) -> None:
        """Set up logging"""
        # Determine log directory, default to output_dir/logs
        log_dir = self.config.log_dir or os.path.join(self.output_dir, "logs")
        # Create log directory if it doesn't exist
        os.makedirs(log_dir, exist_ok=True)

        # Get the root logger instance
        root_logger = logging.getLogger()
        # Set logging level based on configuration (e.g., INFO, DEBUG)
        root_logger.setLevel(getattr(logging, self.config.log_level))

        # Define the log file name with a timestamp
        log_file = os.path.join(log_dir, f"longhorizon_{time.strftime('%Y%m%d_%H%M%S')}.log")
        # Create a file handler for writing logs to disk
        file_handler = logging.FileHandler(log_file)
        # Set format for file logs
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        # Add the file handler to the root logger
        root_logger.addHandler(file_handler)

        # Create a console handler for printing logs to stdout
        console_handler = logging.StreamHandler()
        # Set format for console logs
        console_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        # Add the console handler to the root logger
        root_logger.addHandler(console_handler)

        # Log where the logs are being written
        logger.info(f"Logging to {log_file}")

    def _load_initial_program(self) -> str:
        """Load the initial program from file"""
        # Open the file in read mode
        with open(self.initial_program_path, "r") as f:
            # Read and return the entire content
            return f.read()

    async def run(
        self,
        iterations: Optional[int] = None,
        target_score: Optional[float] = None,
        checkpoint_path: Optional[str] = None,
    ) -> Optional[Program]:
        """
        Run the evolution process with improved parallel processing

        Args:
            iterations: Maximum number of iterations (uses config if None)
            target_score: Target score to reach (continues until reached if specified)
            checkpoint_path: Path to resume from checkpoint

        Returns:
            Best program found
        """
        
        # (+) PHASE 0: RESEARCH
        # Check if browser-based research is enabled in configuration
        if self.config.browser_use.enabled:
            # Infer task from initial program comments or docstring - use first 500 chars as heuristic
            task_desc = self.initial_program_code[:500].replace('\n', ' ')
            
            # Run the research agent to gather context about the task
            research_context = await self.researcher.research_topic(task_desc)
            
            if research_context:
                # Inject findings into the system prompt for ALL LLMs in config
                original_sys_msg = self.config.prompt.system_message
                # Append research findings to the existing system message
                self.config.prompt.system_message = f"{original_sys_msg}\n{research_context}"
                
                # Update existing ensemble models with new system message
                # This explicitly updates the config used by PromptSampler
                self.prompt_sampler.config.system_message = self.config.prompt.system_message
                logger.info("Research findings injected into System Prompt.")

        # Determine maximum iterations: override if provided, else use config
        max_iterations = iterations or self.config.max_iterations

        # Determine starting iteration based on checkpoint availability
        start_iteration = 0
        if checkpoint_path and os.path.exists(checkpoint_path):
            # Load state from checkpoint
            self._load_checkpoint(checkpoint_path)
            # Resume from the next iteration after the checkpoint
            start_iteration = self.database.last_iteration + 1
            logger.info(f"Resuming from checkpoint at iteration {start_iteration}")
        else:
            # Start from the current last iteration in DB (usually 0)
            start_iteration = self.database.last_iteration

        # Determine if the initial program should be added to the database
        # This is true if we are starting fresh and the DB is empty
        should_add_initial = (
            start_iteration == 0
            and len(self.database.programs) == 0
            and not any(
                p.code == self.initial_program_code for p in self.database.programs.values()
            )
        )

        if should_add_initial:
            logger.info("Adding initial program to database")
            # Generate a unique ID for the initial program
            initial_program_id = str(uuid.uuid4())

            # Evaluate the initial program to get baseline metrics
            initial_metrics = await self.evaluator.evaluate_program(
                self.initial_program_code, initial_program_id
            )

            # Create the Program object for the initial code
            initial_program = Program(
                id=initial_program_id,
                code=self.initial_program_code,
                language=self.config.language,
                metrics=initial_metrics,
                iteration_found=start_iteration,
            )

            # Add the initial program to the database
            self.database.add(initial_program)

            # Validation: Check if 'combined_score' exists in metrics
            if "combined_score" not in initial_metrics:
                # Calculate average of numeric metrics as a fallback
                numeric_metrics = [
                    v
                    for v in initial_metrics.values()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                ]
                if numeric_metrics:
                    avg_score = sum(numeric_metrics) / len(numeric_metrics)
                    # Warn the user that 'combined_score' is missing and a fallback is used
                    logger.warning(
                        f"⚠️  No 'combined_score' metric found in evaluation results. "
                        f"Using average of all numeric metrics ({avg_score:.4f}) for evolution guidance. "
                        f"For better evolution results, please modify your evaluator to return a 'combined_score' "
                        f"metric that properly weights different aspects of program performance."
                    )
        else:
            # Log that we are skipping initial addition if resuming
            logger.info(
                f"Skipping initial program addition (resuming from iteration {start_iteration} "
                f"with {len(self.database.programs)} existing programs)"
            )

        # Initialize improved parallel processing
        try:
            # Instantiate the ProcessParallelController
            self.parallel_controller = ProcessParallelController(
                self.config,
                self.evaluation_file,
                self.database,
                self.evolution_tracer,
                file_suffix=self.config.file_suffix,
            )

            # Set up signal handlers for graceful shutdown (e.g., Ctrl+C)
            def signal_handler(signum, frame):
                logger.info(f"Received signal {signum}, initiating graceful shutdown...")
                # Request the parallel controller to stop
                self.parallel_controller.request_shutdown()

                # Set up a secondary handler for immediate exit if user presses Ctrl+C again
                def force_exit_handler(signum, frame):
                    logger.info("Force exit requested - terminating immediately")
                    import sys
                    # Exit the program immediately
                    sys.exit(0)

                # Re-bind SIGINT to the force exit handler
                signal.signal(signal.SIGINT, force_exit_handler)

            # Bind the signal handler to SIGINT and SIGTERM
            signal.signal(signal.SIGINT, signal_handler)
            signal.signal(signal.SIGTERM, signal_handler)

            # Start the parallel worker processes
            self.parallel_controller.start()

            # Define variables for evolution loop logic
            # When starting from iteration 0, we've already done the initial program evaluation
            # So we need to adjust the start_iteration for the actual evolution
            evolution_start = start_iteration
            evolution_iterations = max_iterations

            # If we just added the initial program at iteration 0, start evolution from iteration 1
            if should_add_initial and start_iteration == 0:
                evolution_start = 1
                # User expects max_iterations evolutionary iterations AFTER the initial program
                # So we don't need to reduce evolution_iterations

            # Run evolution with improved parallel processing and checkpoint callback
            await self._run_evolution_with_checkpoints(
                evolution_start, evolution_iterations, target_score
            )

        finally:
            # Cleanup block ensures resources are released even if errors occur
            # Clean up parallel processing resources
            if self.parallel_controller:
                self.parallel_controller.stop()
                self.parallel_controller = None

            # Close evolution tracer file handles
            if self.evolution_tracer:
                self.evolution_tracer.close()
                logger.info("Evolution tracer closed")

        # Retrieve the best program found
        best_program = None
        # Try to get the tracked best program ID from the database
        if self.database.best_program_id:
            best_program = self.database.get(self.database.best_program_id)
            logger.info(f"Using tracked best program: {self.database.best_program_id}")

        # If tracking failed or ID is invalid, calculate best program from DB programs
        if best_program is None:
            best_program = self.database.get_best_program()
            logger.info("Using calculated best program (tracked program not found)")

        # If a best program exists, log it and save it
        if best_program:
            # Check if we stopped early due to reaching target or stagnation
            if (
                hasattr(self, "parallel_controller")
                and self.parallel_controller
                and self.parallel_controller.early_stopping_triggered
            ):
                logger.info(
                    f"🛑 Evolution complete via early stopping. Best program has metrics: "
                    f"{format_metrics_safe(best_program.metrics)}"
                )
            else:
                # Log normal completion
                logger.info(
                    f"Evolution complete. Best program has metrics: "
                    f"{format_metrics_safe(best_program.metrics)}"
                )
            # Save the best program code and metadata to disk
            self._save_best_program(best_program)
            return best_program
        else:
            # Log warning if no programs were found at all
            logger.warning("No valid programs found during evolution")
            return None

    def _log_iteration(
        self,
        iteration: int,
        parent: Program,
        child: Program,
        elapsed_time: float,
    ) -> None:
        """
        Log iteration progress

        Args:
            iteration: Iteration number
            parent: Parent program
            child: Child program
            elapsed_time: Elapsed time in seconds
        """
        # Calculate improvement using safe formatting
        improvement_str = format_improvement_safe(parent.metrics, child.metrics)

        # Log details about the iteration including lineage, timing, and metric changes
        logger.info(
            f"Iteration {iteration+1}: Child {child.id} from parent {parent.id} "
            f"in {elapsed_time:.2f}s. Metrics: "
            f"{format_metrics_safe(child.metrics)} "
            f"(Δ: {improvement_str})"
        )

    def _save_checkpoint(self, iteration: int) -> None:
        """
        Save a checkpoint

        Args:
            iteration: Current iteration number
        """
        # Create base directory for checkpoints
        checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Create specific checkpoint directory for this iteration
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{iteration}")
        os.makedirs(checkpoint_path, exist_ok=True)

        # Save the database state to the checkpoint path
        self.database.save(checkpoint_path, iteration)

        # Identify the best program found so far
        best_program = None
        if self.database.best_program_id:
            best_program = self.database.get(self.database.best_program_id)
        else:
            best_program = self.database.get_best_program()

        if best_program:
            # Save the best program code at this checkpoint
            best_program_path = os.path.join(checkpoint_path, f"best_program{self.file_extension}")
            with open(best_program_path, "w") as f:
                f.write(best_program.code)

            # Save detailed metrics and metadata for the best program
            best_program_info_path = os.path.join(checkpoint_path, "best_program_info.json")
            with open(best_program_info_path, "w") as f:
                import json

                json.dump(
                    {
                        "id": best_program.id,
                        "generation": best_program.generation,
                        "iteration": best_program.iteration_found,
                        "current_iteration": iteration,
                        "metrics": best_program.metrics,
                        "language": best_program.language,
                        "timestamp": best_program.timestamp,
                        "saved_at": time.time(),
                    },
                    f,
                    indent=2,
                )

            # Log that the best program was saved
            logger.info(
                f"Saved best program at checkpoint {iteration} with metrics: "
                f"{format_metrics_safe(best_program.metrics)}"
            )

        # Log the location of the checkpoint
        logger.info(f"Saved checkpoint at iteration {iteration} to {checkpoint_path}")

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        """Load state from a checkpoint directory"""
        # Verify checkpoint directory exists
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint directory {checkpoint_path} not found")

        # Log loading action
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        # Load database state from path
        self.database.load(checkpoint_path)
        # Log success
        logger.info(f"Checkpoint loaded successfully (iteration {self.database.last_iteration})")

    async def _run_evolution_with_checkpoints(
        self, start_iteration: int, max_iterations: int, target_score: Optional[float]
    ) -> None:
        """Run evolution with checkpoint saving support"""
        # Log island-based configuration details
        logger.info(f"Using island-based evolution with {self.config.database.num_islands} islands")
        # Log current island status
        self.database.log_island_status()

        # Run the evolution process via the parallel controller, passing the checkpoint callback
        await self.parallel_controller.run_evolution(
            start_iteration, max_iterations, target_score, checkpoint_callback=self._save_checkpoint
        )

        # Check if shutdown was requested via signal
        if self.parallel_controller.shutdown_event.is_set():
            logger.info("Evolution stopped due to shutdown request")
            return
        # Check if early stopping was triggered
        elif self.parallel_controller.early_stopping_triggered:
            logger.info("Evolution stopped due to early stopping - saving final checkpoint")
            # Continue to save final checkpoint for early stopping

        # Save final checkpoint if needed based on intervals
        # Note: start_iteration here is the evolution start (1 for fresh start, not 0)
        # max_iterations is the number of evolution iterations to run
        final_iteration = start_iteration + max_iterations - 1
        if final_iteration > 0 and final_iteration % self.config.checkpoint_interval == 0:
            self._save_checkpoint(final_iteration)

    def _save_best_program(self, program: Optional[Program] = None) -> None:
        """
        Save the best program

        Args:
            program: Best program (if None, uses the tracked best program)
        """
        # If no program is provided, use the tracked best program from the database
        if program is None:
            if self.database.best_program_id:
                program = self.database.get(self.database.best_program_id)
            else:
                # Fallback to calculating best program if no tracked best program exists
                program = self.database.get_best_program()

        # If still no program, log warning and exit
        if not program:
            logger.warning("No best program found to save")
            return

        # Create directory for the best program output
        best_dir = os.path.join(self.output_dir, "best")
        os.makedirs(best_dir, exist_ok=True)

        # Use the extension from the initial program file to name the output
        filename = f"best_program{self.file_extension}"
        code_path = os.path.join(best_dir, filename)

        # Write the code to file
        with open(code_path, "w") as f:
            f.write(program.code)

        # Save complete program info including metrics to a JSON file
        info_path = os.path.join(best_dir, "best_program_info.json")
        with open(info_path, "w") as f:
            import json

            json.dump(
                {
                    "id": program.id,
                    "generation": program.generation,
                    "iteration": program.iteration_found,
                    "timestamp": program.timestamp,
                    "parent_id": program.parent_id,
                    "metrics": program.metrics,
                    "language": program.language,
                    "saved_at": time.time(),
                },
                f,
                indent=2,
            )

        # Log the success of saving the best program
        logger.info(f"Saved best program to {code_path} with program info to {info_path}")