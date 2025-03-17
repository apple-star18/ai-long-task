"""
Command-line interface for LongHorizon
"""

# Import standard library modules
import argparse # For parsing command-line arguments
import asyncio # For running the asynchronous main loop
import logging # For logging
import os # For file system operations (checking if files exist)
import sys # For system-level operations (like exiting the script)
from typing import Dict, List, Optional # For type hinting

# Import core LongHorizon components
from longhorizon import LongHorizon
from longhorizon.config import Config, load_config

# Initialize a logger for this module
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments"""
    # Create an ArgumentParser object to handle command-line arguments
    parser = argparse.ArgumentParser(description="LongHorizon - Evolutionary coding agent")

    # Define a required positional argument for the initial program file
    parser.add_argument("initial_program", help="Path to the initial program file")

    # Define a required positional argument for the evaluation script
    parser.add_argument(
        "evaluation_file", help="Path to the evaluation file containing an 'evaluate' function"
    )

    # Define an optional argument for the configuration file path
    parser.add_argument("--config", "-c", help="Path to configuration file (YAML)", default=None)

    # Define an optional argument for the output directory
    parser.add_argument("--output", "-o", help="Output directory for results", default=None)

    # Define an optional argument to override the number of iterations
    parser.add_argument(
        "--iterations", "-i", help="Maximum number of iterations", type=int, default=None
    )

    # Define an optional argument to set a target score for early stopping
    parser.add_argument(
        "--target-score", "-t", help="Target score to reach", type=float, default=None
    )

    # Define an optional argument to override the logging level
    parser.add_argument(
        "--log-level",
        "-l",
        help="Logging level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default=None,
    )

    # Define an optional argument to specify a checkpoint to resume from
    parser.add_argument(
        "--checkpoint",
        help="Path to checkpoint directory to resume from (e.g., longhorizon_output/checkpoints/checkpoint_50)",
        default=None,
    )

    # Define optional arguments to override LLM settings directly from the command line
    parser.add_argument("--api-base", help="Base URL for the LLM API", default=None)
    parser.add_argument("--primary-model", help="Primary LLM model name", default=None)
    parser.add_argument("--secondary-model", help="Secondary LLM model name", default=None)

    # Parse the arguments and return the resulting namespace object
    return parser.parse_args()


async def main_async() -> int:
    """
    Main asynchronous entry point for the command-line interface.

    Returns:
        An integer exit code (0 for success, 1 for failure).
    """
    # Parse the command-line arguments
    args = parse_args()

    # --- Input Validation ---
    # Check if the initial program file exists
    if not os.path.exists(args.initial_program):
        print(f"Error: Initial program file '{args.initial_program}' not found")
        return 1

    # Check if the evaluation file exists
    if not os.path.exists(args.evaluation_file):
        print(f"Error: Evaluation file '{args.evaluation_file}' not found")
        return 1

    # --- Configuration Loading ---
    # Load the base configuration from a YAML file or use default settings
    config = load_config(args.config)

    # --- Command-Line Overrides ---
    # Check if any LLM-related CLI arguments were provided
    if args.api_base or args.primary_model or args.secondary_model:
        # Apply command-line overrides to the configuration object
        if args.api_base:
            config.llm.api_base = args.api_base
            print(f"Using API base: {config.llm.api_base}")

        if args.primary_model:
            config.llm.primary_model = args.primary_model
            print(f"Using primary model: {config.llm.primary_model}")

        if args.secondary_model:
            config.llm.secondary_model = args.secondary_model
            print(f"Using secondary model: {config.llm.secondary_model}")

        # Rebuild the list of models in the config to reflect the CLI overrides
        if args.primary_model or args.secondary_model:
            config.llm.rebuild_models()
            print(f"Applied CLI model overrides - active models:")
            for i, model in enumerate(config.llm.models):
                print(f"  Model {i+1}: {model.name} (weight: {model.weight})")

    # --- Main Application Logic ---
    try:
        # Initialize the main LongHorizon controller with the configuration and paths
        longhorizon = LongHorizon(
            initial_program_path=args.initial_program,
            evaluation_file=args.evaluation_file,
            config=config,
            output_dir=args.output,
        )

        # Load from a checkpoint if the path is provided
        if args.checkpoint:
            if not os.path.exists(args.checkpoint):
                print(f"Error: Checkpoint directory '{args.checkpoint}' not found")
                return 1
            print(f"Loading checkpoint from {args.checkpoint}")
            # The database load method handles restoring the state
            longhorizon.database.load(args.checkpoint)
            print(
                f"Checkpoint loaded successfully (iteration {longhorizon.database.last_iteration})"
            )

        # Override the log level if specified on the command line
        if args.log_level:
            logging.getLogger().setLevel(getattr(logging, args.log_level))

        # Run the main evolution process, passing CLI arguments for iterations, target score, and checkpoint path
        best_program = await longhorizon.run(
            iterations=args.iterations,
            target_score=args.target_score,
            checkpoint_path=args.checkpoint,
        )

        # --- Final Output ---
        # Find the path to the latest checkpoint for user convenience
        checkpoint_dir = os.path.join(longhorizon.output_dir, "checkpoints")
        latest_checkpoint = None
        if os.path.exists(checkpoint_dir):
            checkpoints = [
                os.path.join(checkpoint_dir, d)
                for d in os.listdir(checkpoint_dir)
                if os.path.isdir(os.path.join(checkpoint_dir, d))
            ]
            if checkpoints:
                # Sort checkpoints numerically by their iteration number suffix to find the latest
                latest_checkpoint = sorted(
                    checkpoints, key=lambda x: int(x.split("_")[-1]) if "_" in x else 0
                )[-1]

        # Print a summary of the results
        print(f"\nEvolution complete!")
        print(f"Best program metrics:")
        # Iterate through the metrics of the best program and print them
        for name, value in best_program.metrics.items():
            # Handle mixed types: format numbers as floats, others as strings for clean output
            if isinstance(value, (int, float)):
                print(f"  {name}: {value:.4f}")
            else:
                print(f"  {name}: {value}")

        # If a checkpoint was created, show the user how to resume from it
        if latest_checkpoint:
            print(f"\nLatest checkpoint saved at: {latest_checkpoint}")
            print(f"To resume, use: --checkpoint {latest_checkpoint}")

        # Return a success exit code
        return 0

    except Exception as e:
        # Catch any exceptions that occur during initialization or execution
        print(f"Error: {str(e)}")
        import traceback
        # Print the full traceback for debugging
        traceback.print_exc()
        # Return a failure exit code
        return 1


def main() -> int:
    """
    Main synchronous entry point for the script.

    Returns:
        The exit code from the asynchronous main function.
    """
    # Use asyncio.run() to start the asyncio event loop and run the main_async function
    return asyncio.run(main_async())


# Standard Python entry point check
if __name__ == "__main__":
    # Call the main function and exit with its return code
    sys.exit(main())