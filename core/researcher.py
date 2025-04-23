"""
Researcher Module: The "SOTA Hunter"
Uses Browser Use to conduct background research before evolution begins or during iteration.
"""
# Import logging for tracking research status and errors
import logging
# Import os for accessing environment variables (API keys)
import os
# Import sys for system-level operations
import sys

# Optional import handling to allow LongHorizon to run without browser-use installed
try:
    # Attempt to import core components from browser_use
    from browser_use import Agent, Browser
    # Attempt to import LangChain OpenAI integration (required by browser_use)
    from langchain_openai import ChatOpenAI
    # Set flag to True if imports succeed
    BROWSER_USE_AVAILABLE = True
except ImportError:
    # Set flag to False if dependencies are missing
    BROWSER_USE_AVAILABLE = False

# Import configuration class for type hinting
from longhorizon.config import BrowserUseConfig

# Initialize module-level logger
logger = logging.getLogger(__name__)


class Researcher:
    """
    Encapsulates logic for autonomous web research using the Browser Use library.
    """
    def __init__(self, config: BrowserUseConfig):
        # Store the configuration object
        self.config = config
        
    async def research_topic(self, task_description: str) -> str:
        """
        Conducts autonomous web research to find the best algorithms or solutions for the task.
        
        Args:
            task_description: A string describing the coding task or problem to solve.
            
        Returns:
            A formatted string containing research findings, or an empty string if disabled/failed.
        """
        # Check if research is enabled in the configuration
        if not self.config.enabled:
            return ""
            
        # Check if the required external libraries are installed
        if not BROWSER_USE_AVAILABLE:
            logger.warning("Browser Use not installed. Skipping research phase. Install with 'pip install browser-use langchain-openai'")
            return ""

        # Log that the research phase is starting
        logger.info(f"🕵️ Researcher: Hunting for SOTA algorithms/info for: {task_description}...")

        # Initialize the Browser instance with configuration settings
        browser = Browser(
            config={
                # Headless mode determines if the browser UI is visible
                "headless": self.config.headless,
            }
        )

        # Prompt engineering for the research agent
        # This instructs the agent on specifically what to look for and how to summarize it
        research_task = (
            f"Perform deep technical research on: '{task_description}'. "
            "1. Search Google/GitHub/ArXiv for state-of-the-art implementations or libraries. "
            "2. If a library is found, find its installation command and a basic usage example. "
            "3. If an algorithm is found, summarize the core math or logic. "
            f"Visit at most {self.config.search_depth} relevant pages. "
            "Summarize your findings concisely for a software engineer."
        )

        # Ensure OpenAI API key is available for LangChain (required by Browser Use agent)
        if not os.environ.get("OPENAI_API_KEY"):
            logger.warning("OPENAI_API_KEY not found. Browser Use requires it.")
            return ""

        # Begin the agent execution block
        try:
            # Initialize the Agent with the task, LLM, and browser instance
            agent = Agent(
                task=research_task,
                # Use ChatOpenAI as the driving LLM (model specified in config)
                llm=ChatOpenAI(model=self.config.model),
                browser=browser,
            )

            # Run the agent asynchronously with a limit on actions/steps
            history = await agent.run(max_steps=self.config.max_actions)
            # Extract the final result string from the execution history
            result = history.final_result()
            
            # If a result was found, format it for injection into the system prompt
            if result:
                logger.info("✅ Researcher: Findings acquired.")
                formatted_result = (
                    "\n\n# 🧠 AUTOMATED RESEARCH FINDINGS (SOTA CONTEXT)\n"
                    "The following insights were gathered from the web before evolution started:\n"
                    f"{result}\n"
                    "---------------------------------------------------\n"
                )
                return formatted_result
            else:
                # Log warning if the agent completed but returned nothing
                logger.warning("Researcher returned no results.")
                return ""
            
        except Exception as e:
            # Catch and log any errors during the browsing session (e.g., network issues, parsing errors)
            logger.error(f"Researcher failed: {e}")
            return ""
        finally:
            # Ensure the browser process is closed to prevent resource leaks
            await browser.close()