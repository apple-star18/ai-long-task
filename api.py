"""
High-level API for using LongHorizon as a library
"""

# Import standard library modules
import asyncio # For running asynchronous code
import tempfile # For creating temporary files and directories
import os # For file system operations
import uuid # For generating unique IDs
import inspect # For inspecting source code of functions and classes
from typing import Union, Callable, Optional, List, Dict, Any, Tuple # For type hinting
from dataclasses import dataclass # For creating simple data classes
from pathlib import Path # For object-oriented path handling

# Import core LongHorizon components
from longhorizon.core.controller import LongHorizon
from longhorizon.config import Config, load_config, LLMModelConfig
from longhorizon.data.database import Program


@dataclass
class EvolutionResult:
    """A dataclass to hold the final result of an evolution run."""

    best_program: Optional[Program] # The full Program object of the best solution
    best_score: float # The primary score of the best solution
    best_code: str # The source code of the best solution
    metrics: Dict[str, Any] # The full metrics dictionary of the best solution
    output_dir: Optional[str] # The directory where results were saved (None if cleaned up)

    def __repr__(self):
        """Provide a concise string representation of the result."""
        return f"EvolutionResult(best_score={self.best_score:.4f})"


def run_evolution(
    initial_program: Union[str, Path, List[str]],
    evaluator: Union[str, Path, Callable],
    config: Union[str, Path, Config, None] = None,
    iterations: Optional[int] = None,
    output_dir: Optional[str] = None,
    cleanup: bool = True,
) -> EvolutionResult:
    """
    Run evolution with flexible inputs - this is the main library API.

    Args:
        initial_program: Can be a path to a program file, the program code as a string, or a list of code lines.
        evaluator: Can be a path to an evaluator file or a Python callable that takes a program_path and returns a metrics dict.
        config: Can be a path to a config YAML file, a Config object, or None to use defaults.
        iterations: Number of iterations to run (overrides the value in the config).
        output_dir: Directory to save outputs (a temporary directory is used if None).
        cleanup: If True, temporary files and directories created during the run will be deleted.

    Returns:
        An EvolutionResult object containing the best program and its metrics.
    """
    # Use asyncio.run to execute the asynchronous implementation of the evolution process.
    return asyncio.run(
        _run_evolution_async(initial_program, evaluator, config, iterations, output_dir, cleanup)
    )


async def _run_evolution_async(
    initial_program: Union[str, Path, List[str]],
    evaluator: Union[str, Path, Callable],
    config: Union[str, Path, Config, None],
    iterations: Optional[int],
    output_dir: Optional[str],
    cleanup: bool,
) -> EvolutionResult:
    """Asynchronous implementation of the run_evolution function."""

    temp_dir = None
    temp_files = []

    try:
        # --- Handle Configuration ---
        if config is None:
            # If no config is provided, create a default one.
            config_obj = Config()
        elif isinstance(config, Config):
            # If a Config object is provided, use it directly.
            config_obj = config
        else:
            # If a path is provided, load the config from the YAML file.
            config_obj = load_config(str(config))

        # Validate that at least one LLM model is configured.
        if not config_obj.llm.models:
            raise ValueError(
                "No LLM models configured. Please provide a config with LLM models, or set up "
                "your configuration with models. For example:\n\n"
                "from longhorizon.config import Config, LLMModelConfig\n"
                "config = Config()\n"
                "config.llm.models = [LLMModelConfig(name='gpt-4', api_key='your-key')]\n"
                "result = run_evolution(program, evaluator, config=config)"
            )

        # --- Set up Output Directory ---
        if output_dir is None and cleanup:
            # If no output directory is specified and cleanup is enabled, create a temporary directory.
            temp_dir = tempfile.mkdtemp(prefix="longhorizon_")
            actual_output_dir = temp_dir
        else:
            # Otherwise, use the specified directory or a default one.
            actual_output_dir = output_dir or "longhorizon_output"
            os.makedirs(actual_output_dir, exist_ok=True)

        # --- Process Inputs ---
        # Convert the initial_program input into a file path, creating a temp file if necessary.
        program_path = _prepare_program(initial_program, temp_dir, temp_files)
        # Convert the evaluator input into a file path, creating a temp file if necessary.
        evaluator_path = _prepare_evaluator(evaluator, temp_dir, temp_files)

        # --- Run Evolution ---
        # Create the main LongHorizon controller.
        controller = LongHorizon(
            initial_program_path=program_path,
            evaluation_file=evaluator_path,
            config=config_obj,
            output_dir=actual_output_dir,
        )

        # Run the evolution process.
        best_program = await controller.run(iterations=iterations)

        # --- Prepare and Return Result ---
        best_score = 0.0
        metrics = {}
        best_code = ""

        if best_program:
            best_code = best_program.code
            metrics = best_program.metrics or {}

            # Determine the best score, prioritizing 'combined_score' if available.
            if "combined_score" in metrics:
                best_score = metrics["combined_score"]
            elif metrics:
                # Fallback to averaging all numeric metrics.
                numeric_metrics = [v for v in metrics.values() if isinstance(v, (int, float))]
                if numeric_metrics:
                    best_score = sum(numeric_metrics) / len(numeric_metrics)

        return EvolutionResult(
            best_program=best_program,
            best_score=best_score,
            best_code=best_code,
            metrics=metrics,
            # Return the output directory path only if cleanup is disabled.
            output_dir=actual_output_dir if not cleanup else None,
        )

    finally:
        # --- Cleanup ---
        # Clean up temporary files and directories if requested.
        if cleanup:
            for temp_file in temp_files:
                try:
                    os.unlink(temp_file)
                except OSError:
                    pass
            if temp_dir and os.path.exists(temp_dir):
                import shutil
                try:
                    shutil.rmtree(temp_dir)
                except OSError:
                    pass


def _prepare_program(
    initial_program: Union[str, Path, List[str]], temp_dir: Optional[str], temp_files: List[str]
) -> str:
    """Helper function to convert the flexible 'initial_program' input into a file path."""

    # If the input is already a path to an existing file, use it directly.
    if isinstance(initial_program, (str, Path)):
        if os.path.exists(str(initial_program)):
            return str(initial_program)

    # If it's not a path, treat it as code content.
    if isinstance(initial_program, list):
        # Join a list of lines into a single string.
        code = "\n".join(initial_program)
    else:
        # It's already a string.
        code = str(initial_program)

    # Ensure the code has evolution markers. If not, wrap the entire code in them.
    if "EVOLVE-BLOCK-START" not in code:
        code = f"""# EVOLVE-BLOCK-START
{code}
# EVOLVE-BLOCK-END"""

    # Write the code to a temporary file.
    if temp_dir is None:
        temp_dir = tempfile.gettempdir()

    program_file = os.path.join(temp_dir, f"program_{uuid.uuid4().hex[:8]}.py")
    with open(program_file, "w") as f:
        f.write(code)
    # Keep track of the temporary file for later cleanup.
    temp_files.append(program_file)

    return program_file


def _prepare_evaluator(
    evaluator: Union[str, Path, Callable], temp_dir: Optional[str], temp_files: List[str]
) -> str:
    """Helper function to convert the flexible 'evaluator' input into a file path."""

    # If the input is already a path to an existing file, use it directly.
    if isinstance(evaluator, (str, Path)):
        if os.path.exists(str(evaluator)):
            return str(evaluator)

    # If the input is a Python callable (a function).
    if callable(evaluator):
        # Create a unique global name for this evaluator function.
        evaluator_id = f"_longhorizon_evaluator_{uuid.uuid4().hex[:8]}"
        # Store the function in the global scope of this module so the generated wrapper can find it.
        globals()[evaluator_id] = evaluator

        # Create the source code for a wrapper module that imports and calls the user's function.
        evaluator_code = f"""
# This is a wrapper for a user-provided evaluator function.
import {__name__} as api_module

def evaluate(program_path):
    '''This wrapper calls the user's evaluator function.'''
    user_evaluator = getattr(api_module, '{evaluator_id}')
    return user_evaluator(program_path)
"""
    else:
        # If it's not a path or a callable, treat it as a string of evaluator code.
        evaluator_code = str(evaluator)
        # Ensure the code contains the required 'evaluate' function.
        if "def evaluate" not in evaluator_code:
            raise ValueError("Evaluator code must contain an 'evaluate(program_path)' function")

    # Write the evaluator code to a temporary file.
    if temp_dir is None:
        temp_dir = tempfile.gettempdir()

    eval_file = os.path.join(temp_dir, f"evaluator_{uuid.uuid4().hex[:8]}.py")
    with open(eval_file, "w") as f:
        f.write(evaluator_code)
    # Keep track of the temporary file for cleanup.
    temp_files.append(eval_file)

    return eval_file


# --- Additional Helper Functions for Common Use Cases ---

def evolve_function(
    func: Callable, test_cases: List[Tuple[Any, Any]], iterations: int = 100, **kwargs
) -> EvolutionResult:
    """
    Evolve a specific Python function based on a set of test cases.

    Args:
        func: The initial function to evolve.
        test_cases: A list of (input, expected_output) tuples for validation.
        iterations: The number of evolution iterations to run.
        **kwargs: Additional arguments to pass to the main `run_evolution` function.

    Returns:
        An EvolutionResult object with the optimized function.
    """

    # Get the source code of the provided function.
    func_source = inspect.getsource(func)
    func_name = func.__name__

    # Ensure the function source has evolution markers. If not, add them around the function body.
    if "EVOLVE-BLOCK-START" not in func_source:
        lines = func_source.split("\n")
        # Find the line where the function is defined.
        func_def_line = next(i for i, line in enumerate(lines) if line.strip().startswith("def "))

        # A simplified approach to find the end of the function by looking for a change in indentation.
        indent = len(lines[func_def_line]) - len(lines[func_def_line].lstrip())
        func_end = len(lines)
        for i in range(func_def_line + 1, len(lines)):
            if lines[i].strip() and (len(lines[i]) - len(lines[i].lstrip())) <= indent:
                func_end = i
                break

        # Insert evolution markers into the source code.
        lines.insert(func_def_line + 1, " " * (indent + 4) + "# EVOLVE-BLOCK-START")
        lines.insert(func_end + 1, " " * (indent + 4) + "# EVOLVE-BLOCK-END")
        func_source = "\n".join(lines)

    # Create a custom evaluator function that runs the test cases against the evolved code.
    def evaluator(program_path):
        import importlib.util
        
        # Load the evolved program from its file path.
        spec = importlib.util.spec_from_file_location("evolved", program_path)
        if spec is None or spec.loader is None:
            return {"score": 0.0, "error": "Failed to load program"}

        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            return {"score": 0.0, "error": f"Failed to execute program: {str(e)}"}

        if not hasattr(module, func_name):
            return {"score": 0.0, "error": f"Function '{func_name}' not found"}

        evolved_func = getattr(module, func_name)
        correct = 0
        total = len(test_cases)
        errors = []

        # Run each test case.
        for input_val, expected in test_cases:
            try:
                # Handle mutable inputs like lists by making a copy.
                test_input = input_val.copy() if isinstance(input_val, list) else input_val
                result = evolved_func(test_input)
                if result == expected:
                    correct += 1
                else:
                    errors.append(f"Input {input_val}: expected {expected}, got {result}")
            except Exception as e:
                errors.append(f"Input {input_val}: {str(e)}")

        # Return the metrics.
        return {
            "score": correct / total,
            "test_pass_rate": correct / total,
            "tests_passed": correct,
            "total_tests": total,
            "errors": errors[:3],  # Limit error details in metrics.
        }

    # Call the main evolution function with the generated program and evaluator.
    return run_evolution(
        initial_program=func_source, evaluator=evaluator, iterations=iterations, **kwargs
    )


def evolve_algorithm(
    algorithm_class: type, benchmark: Callable, iterations: int = 100, **kwargs
) -> EvolutionResult:
    """
    Evolve an algorithm implemented as a class based on a benchmark function.

    Args:
        algorithm_class: The initial class to evolve.
        benchmark: A function that takes an instance of the class and returns a metrics dictionary.
        iterations: The number of evolution iterations.
        **kwargs: Additional arguments for `run_evolution`.

    Returns:
        An EvolutionResult with the optimized algorithm class.
    """

    # Get the source code of the provided class.
    class_source = inspect.getsource(algorithm_class)

    # Ensure the class has evolution markers.
    if "EVOLVE-BLOCK-START" not in class_source:
        lines = class_source.split("\n")
        class_def_line = next(i for i, line in enumerate(lines) if line.strip().startswith("class "))
        indent = len(lines[class_def_line]) - len(lines[class_def_line].lstrip())
        lines.insert(class_def_line + 1, " " * (indent + 4) + "# EVOLVE-BLOCK-START")
        lines.append(" " * (indent + 4) + "# EVOLVE-BLOCK-END")
        class_source = "\n".join(lines)

    # Create a custom evaluator that uses the benchmark function.
    def evaluator(program_path):
        import importlib.util

        # Load the evolved program.
        spec = importlib.util.spec_from_file_location("evolved", program_path)
        if spec is None or spec.loader is None:
            return {"score": 0.0, "error": "Failed to load program"}

        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            return {"score": 0.0, "error": f"Failed to execute program: {str(e)}"}

        if not hasattr(module, algorithm_class.__name__):
            return {"score": 0.0, "error": f"Class '{algorithm_class.__name__}' not found"}

        EvolvedAlgorithmClass = getattr(module, algorithm_class.__name__)

        try:
            # Instantiate the evolved class and run the benchmark.
            instance = EvolvedAlgorithmClass()
            metrics = benchmark(instance)
            return metrics if isinstance(metrics, dict) else {"score": metrics}
        except Exception as e:
            return {"score": 0.0, "error": str(e)}

    # Call the main evolution function.
    return run_evolution(
        initial_program=class_source, evaluator=evaluator, iterations=iterations, **kwargs
    )


def evolve_code(
    initial_code: str, evaluator: Callable[[str], Dict[str, Any]], iterations: int = 100, **kwargs
) -> EvolutionResult:
    """
    A general-purpose function to evolve an arbitrary code string with a custom evaluator.

    Args:
        initial_code: The initial code string to evolve.
        evaluator: A function that takes a program path and returns a metrics dictionary.
        iterations: The number of evolution iterations.
        **kwargs: Additional arguments for `run_evolution`.

    Returns:
        An EvolutionResult with the optimized code.
    """
    # This is a direct wrapper around the main run_evolution function.
    return run_evolution(
        initial_program=initial_code, evaluator=evaluator, iterations=iterations, **kwargs
    )