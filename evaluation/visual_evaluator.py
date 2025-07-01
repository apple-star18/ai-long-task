"""
Visual Evaluator: The "Eyes" of the system.
Uses OpenAI Computer Use to judge UI outputs, plots, or visual profilers.
"""
# Import standard library modules
import base64 # For encoding image data
import time # For delays
import subprocess # For running the program in a separate process
import os # For environment variable access
import sys # For getting the python executable path
import logging # For logging
import asyncio # For asynchronous operations
from typing import Dict, Any, Tuple, Optional # For type hinting

# Optional OpenAI SDK import to keep system runnable if it's not installed
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# Import local configuration and result structures
from longhorizon.config import ComputerUseConfig
from longhorizon.evaluation.result import EvaluationResult

# Initialize module logger
logger = logging.getLogger(__name__)

class VisualEvaluator:
    """
    Manages the process of running a program that produces visual output,
    capturing the screen, and using a multimodal LLM to evaluate the result.
    """
    def __init__(self, config: ComputerUseConfig):
        # Store the configuration object
        self.config = config
        self.client = None
        
        # Initialize the OpenAI client if enabled and dependencies are met
        if self.config.enabled and OPENAI_AVAILABLE:
            api_key = os.environ.get("OPENAI_API_KEY")
            if api_key:
                self.client = OpenAI(api_key=api_key)
            else:
                # Log a warning if the API key is missing
                logger.warning("Visual Evaluator enabled but OPENAI_API_KEY missing.")
        elif self.config.enabled and not OPENAI_AVAILABLE:
            # Log a warning if the 'openai' package is not installed
            logger.warning("Visual Evaluator enabled but 'openai' package not found.")
        
    def _take_screenshot(self) -> Optional[str]:
        """
        Captures the screen and returns it as a base64 encoded string. 
        Uses pyautogui for cross-platform support.
        """
        try:
            # Dynamically import pyautogui to avoid making it a hard dependency
            import pyautogui
            import io
            
            # Take a screenshot of the entire screen
            screenshot = pyautogui.screenshot()
            
            # Save the screenshot to an in-memory buffer
            buffer = io.BytesIO()
            screenshot.save(buffer, format="PNG")
            
            # Encode the image bytes to a base64 string
            return base64.b64encode(buffer.getvalue()).decode("utf-8")
        except ImportError:
            logger.error("pyautogui not installed. Cannot take screenshot. Please run 'pip install pyautogui'.")
            return None
        except Exception as e:
            logger.error(f"Screenshot failed: {e}")
            return None

    async def evaluate_visually(self, program_path: str, instruction: str) -> EvaluationResult:
        """
        Runs the code, takes a screenshot, and asks a multimodal model if it looks correct.
        
        Args:
            program_path: The file path to the Python script to execute.
            instruction: The natural language instruction describing what the visual output should look like.
            
        Returns:
            An EvaluationResult object with metrics and artifacts.
        """
        # Abort if not enabled or client is not initialized
        if not self.config.enabled or not self.client:
            return EvaluationResult(metrics={"visual_score": 0.0, "error": 1.0})

        logger.info(f"👁️ Visual Evaluator: Inspecting {program_path}...")

        # 1. Execute the evolved program in a separate process
        # This prevents the program from blocking the main evolution loop
        process = None
        try:
            # Popen starts the process and continues
            process = subprocess.Popen([sys.executable, program_path])
        except Exception as e:
             # If the program fails to even launch, return an error
             return EvaluationResult(metrics={"visual_score": 0.0}, artifacts={"stderr": f"Failed to launch: {e}"})
        
        try:
            # 2. Wait for the UI/plot to render. This delay is configurable.
            # Use asyncio.sleep for a non-blocking wait.
            await asyncio.sleep(self.config.screenshot_delay)
            
            # 3. Capture the screen state
            # Run the blocking screenshot function in a separate thread to avoid blocking the event loop.
            loop = asyncio.get_running_loop()
            b64_image = await loop.run_in_executor(None, self._take_screenshot)
            
            if not b64_image:
                 # If screenshot fails, return an error
                 return EvaluationResult(metrics={"visual_score": 0.0}, artifacts={"stderr": "Screenshot failed"})

            # 4. Ask the multimodal model to evaluate the screenshot
            # This uses the OpenAI API for multimodal models
            # It's run in an executor because the OpenAI client library can be blocking.
            response = await loop.run_in_executor(None, lambda: self.client.chat.completions.create(
                model=self.config.model,
                messages=[{
                    "role": "user",
                    "content": [
                        # The text part of the prompt
                        {"type": "text", "text": f"Evaluate this screen against this goal: '{instruction}'. If it passes, say 'SUCCESS'. If not, explain why."},
                        # The image part of the prompt
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_image}"}}
                    ]
                }],
                max_tokens=300
            ))
            
            # Extract the model's text response
            analysis = response.choices[0].message.content
            
            # Basic heuristic: Check if the model's response contains the word "SUCCESS"
            is_success = "SUCCESS" in str(analysis).upper()
            
            # Return a structured result
            return EvaluationResult(
                metrics={"visual_score": 1.0 if is_success else 0.0, "combined_score": 1.0 if is_success else 0.0},
                artifacts={
                    "visual_analysis": str(analysis),
                    "screenshot_captured": "true" # Flag that a screenshot was taken
                }
            )
            
        except Exception as e:
            logger.error(f"Visual evaluation failed: {e}")
            return EvaluationResult(metrics={"visual_score": 0.0, "error": 1.0}, artifacts={"stderr": str(e)})
        finally:
            # 5. Clean up: Ensure the subprocess is terminated regardless of success or failure
            if process:
                process.kill()