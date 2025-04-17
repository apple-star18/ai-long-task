"""
Iteration Controller for LongHorizon

This module handles the execution of a single evolutionary iteration,
including sampling, prompt construction, code generation, library management,
and evaluation.
"""

# Import asyncio for asynchronous operations (LLM calls, evaluation)
import asyncio
# Import os for operating system interactions (file paths, environment variables)
import os
# Import uuid to generate unique identifiers for programs
import uuid
# Import logging to record events, warnings, and errors
import logging
# Import time to measure iteration duration
import time
# Import re (regular expressions) for parsing code and finding imports
import re
# Import sys to access Python interpreter paths
import sys
# Import subprocess to run shell commands (pip install)
import subprocess
# Import importlib.util to check if Python modules are installed
import importlib.util
# Import dataclasses to create structured data objects
from dataclasses import dataclass

# Import core data structures for storing programs
from longhorizon.data.database import Program, ProgramDatabase
# Import configuration management
from longhorizon.config import Config
# Import the code evaluator
from longhorizon.evaluation.evaluator import Evaluator
# Import the LLM interface
from longhorizon.llm.ensemble import LLMEnsemble
# Import the prompt construction logic
from longhorizon.prompts.sampler import PromptSampler
# Import utilities for handling code modifications (diffs vs rewrites)
from longhorizon.utils.code_utils import (
    apply_diff,
    extract_diffs,
    format_diff_summary,
    parse_full_rewrite,
)
# (+) Import Researcher for web-based context gathering and library docs
from longhorizon.core.researcher import Researcher

@dataclass
class Result:
    """Resulting program and metrics from an iteration of LongHorizon"""
    # The generated source code of the child program
    child_program: str = None
    # The parent program object
    parent: str = None
    # Dictionary of metrics returned by the evaluator
    child_metrics: str = None
    # Time taken to complete the iteration in seconds
    iteration_time: float = None
    # The prompt dictionary sent to the LLM
    prompt: str = None
    # The raw text response from the LLM
    llm_response: str = None
    # Any artifacts produced during evaluation (images, logs, etc.)
    artifacts: dict = None


async def run_iteration_with_shared_db(
    iteration: int,
    config: Config,
    database: ProgramDatabase,
    evaluator: Evaluator,
    llm_ensemble: LLMEnsemble,
    prompt_sampler: PromptSampler,
):
    """
    Run a single iteration using shared memory database

    This is optimized for use with persistent worker processes.
    """
    # Initialize logger for this specific module scope
    logger = logging.getLogger(__name__)

    try:
        # Sample a parent program and a list of inspiration programs from the database
        # This uses the selection strategy defined in the database config (e.g., tournament selection)
        parent, inspirations = database.sample(num_inspirations=config.prompt.num_top_programs)

        # Retrieve any stored artifacts associated with the parent program
        # Artifacts might include previous run logs, error messages, or documentation
        parent_artifacts = database.get_artifacts(parent.id)

        # Get island-specific top programs to maintain population diversity
        # If 'island' metadata is missing, default to the current database island
        parent_island = parent.metadata.get("island", database.current_island)
        # Get the top 5 programs from the specific island for context
        island_top_programs = database.get_top_programs(5, island_idx=parent_island)
        # Get the 3 most recently added programs from the island to show progression
        island_previous_programs = database.get_top_programs(3, island_idx=parent_island)

        # Build the prompt dictionary containing system and user messages
        prompt = prompt_sampler.build_prompt(
            current_program=parent.code,  # The code to be mutated
            parent_program=parent.code,   # Same as current in this context
            program_metrics=parent.metrics, # Performance scores of the parent
            previous_programs=[p.to_dict() for p in island_previous_programs], # Recent history
            top_programs=[p.to_dict() for p in island_top_programs], # Best performers
            inspirations=[p.to_dict() for p in inspirations], # Cross-over inspirations
            language=config.language, # Programming language (e.g., python)
            evolution_round=iteration, # Current generation count
            diff_based_evolution=config.diff_based_evolution, # Boolean: use diffs or full rewrite
            program_artifacts=parent_artifacts if parent_artifacts else None, # Extra context
            feature_dimensions=database.config.feature_dimensions, # MAP-Elites dimensions
        )

        # Initialize the result object with the parent context
        result = Result(parent=parent)
        # Record the start time of the generation process
        iteration_start = time.time()

        # Generate code modification by calling the LLM asynchronously
        llm_response = await llm_ensemble.generate_with_context(
            system_message=prompt["system"],
            messages=[{"role": "user", "content": prompt["user"]}],
        )

        # Logic branch: Handle Diff-based evolution vs Full Rewrite
        if config.diff_based_evolution:
            # Extract specific diff blocks (search/replace) from the LLM response
            diff_blocks = extract_diffs(llm_response, config.diff_pattern)

            # If no valid diff blocks are found, log a warning and abort this iteration
            if not diff_blocks:
                logger.warning(f"Iteration {iteration+1}: No valid diffs found in response")
                return None

            # Apply the extracted diffs to the parent code to create child code
            child_code = apply_diff(parent.code, llm_response, config.diff_pattern)
            # Create a summary string of changes for metadata
            changes_summary = format_diff_summary(diff_blocks)
        else:
            # Parse the full code block from the LLM response
            new_code = parse_full_rewrite(llm_response, config.language)

            # If no valid code block found, log a warning and abort
            if not new_code:
                logger.warning(f"Iteration {iteration+1}: No valid code found in response")
                return None

            # Set child code to the parsed rewrite
            child_code = new_code
            changes_summary = "Full rewrite"

        # Check if the generated code exceeds the configured maximum length
        if len(child_code) > config.max_code_length:
            logger.warning(
                f"Iteration {iteration+1}: Generated code exceeds maximum length "
                f"({len(child_code)} > {config.max_code_length})"
            )
            return None

        # (+) LIBRARY HUNTER LOGIC START
        # This block dynamically detects, searches for, and installs missing Python libraries
        
        # Check if browser usage (research capabilities) is enabled in config
        if config.browser_use.enabled:
            # 1. Detect imports in Python using regex
            # Looks for 'import X' or 'from X' at the start of lines
            new_imports = set(re.findall(r'^\s*(?:import|from)\s+(\w+)', child_code, re.MULTILINE))
            
            # 2. Check if detected libraries are actually installed
            missing_libs = []
            # Define a small set of standard libraries to ignore (optimization)
            standard_libs = {'sys', 'os', 're', 'time', 'math', 'json', 'random', 'subprocess', 'asyncio', 'logging'}
            
            # Iterate through found imports
            for lib in new_imports:
                if lib in standard_libs: continue # Skip if it's a known standard library
                
                # Use importlib to check if the module spec exists in the environment
                if importlib.util.find_spec(lib) is None:
                    missing_libs.append(lib)

            # If we found missing external dependencies
            if missing_libs:
                logger.info(f"📦 Library Hunter: Detected new dependencies: {missing_libs}")
                
                # 3. Research & Install process
                # Instantiate the Researcher with browser config
                researcher = Researcher(config.browser_use)
                
                for lib in missing_libs:
                    # Search PyPI or documentation to understand how to use/install the lib
                    usage_docs = await researcher.research_topic(f"How to install and use python library: {lib}")
                    
                    # Attempt to install the library via pip
                    try:
                        logger.info(f"Installing missing library: {lib}...")
                        # Run pip install in a subprocess using the current python executable
                        subprocess.check_call([sys.executable, "-m", "pip", "install", lib])
                        
                        # 4. Inject usage docs into the artifacts
                        # This ensures that future prompts or debugging steps have context on this new library
                        if parent_artifacts is None: parent_artifacts = {}
                        # Store the researched documentation in the artifacts dictionary
                        parent_artifacts[f"docs_{lib}"] = usage_docs
                        logger.info(f"✅ Installed {lib} and captured docs.")
                        
                    except subprocess.CalledProcessError:
                        # Log error if pip install fails, but continue execution (code might still run or fail later)
                        logger.error(f"❌ Failed to install {lib}")
        # (+) LIBRARY HUNTER LOGIC END

        # Evaluate the child program using the configured evaluator
        child_id = str(uuid.uuid4())
        # Await the asynchronous evaluation (runs the code, checks output)
        result.child_metrics = await evaluator.evaluate_program(child_code, child_id)

        # Retrieve any artifacts created during evaluation (e.g. plots, files)
        artifacts = evaluator.get_pending_artifacts(child_id)

        # Determine the key to use for storing prompt history
        template_key = "full_rewrite_user" if not config.diff_based_evolution else "diff_user"

        # Create the new Program object representing the child
        result.child_program = Program(
            id=child_id, # Unique ID
            code=child_code, # The source code
            language=config.language, # Language
            parent_id=parent.id, # Link to parent
            generation=parent.generation + 1, # Increment generation count
            metrics=result.child_metrics, # Store evaluation results
            iteration_found=iteration, # Store when it was found
            metadata={
                "changes": changes_summary, # Summary of what changed
                "parent_metrics": parent.metrics, # Snapshop of parent performance
            },
            prompts=(
                # If logging prompts is enabled, store the prompt and response
                {
                    template_key: {
                        "system": prompt["system"],
                        "user": prompt["user"],
                        "responses": [llm_response] if llm_response is not None else [],
                    }
                }
                if database.config.log_prompts
                else None
            ),
        )

        # Populate the result object with final data
        result.prompt = prompt
        result.llm_response = llm_response
        result.artifacts = artifacts
        # Calculate total duration
        result.iteration_time = time.time() - iteration_start
        result.iteration = iteration

        # Return the successful result object
        return result

    except Exception as e:
        # Catch any errors during the iteration (LLM failure, eval error, etc.)
        logger.exception(f"Error in iteration {iteration}: {e}")
        # Return None to signal failure to the controller
        return None