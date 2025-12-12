"""
Async utilities for LongHorizon
"""

# Import standard library modules
import asyncio # The core library for asynchronous programming in Python
import functools # Provides tools for working with functions, like 'wraps' for decorators
import logging # For logging events and errors
import time # For time-related functions (not used directly, but contextually relevant)
from typing import Any, Callable, Dict, List, Optional, TypeVar, Union # For type hinting

# Initialize a logger for this module
logger = logging.getLogger(__name__)

# Define a generic TypeVar for use in function signatures to indicate any type
T = TypeVar("T")


def run_in_executor(f: Callable) -> Callable:
    """
    Decorator to run a synchronous (blocking) function in an executor (a separate thread).
    This makes a regular function awaitable and prevents it from blocking the asyncio event loop.

    Args:
        f: The synchronous function to decorate.

    Returns:
        An awaitable wrapper around the original function.
    """

    # functools.wraps preserves the original function's metadata (name, docstring, etc.)
    @functools.wraps(f)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        # Get the current asyncio event loop
        loop = asyncio.get_event_loop()
        # Use functools.partial to create a new function with the arguments already bound
        # Then, run this new function in the default thread pool executor of the event loop
        return await loop.run_in_executor(None, functools.partial(f, *args, **kwargs))

    return wrapper


async def run_with_timeout(
    coro: Callable, timeout: float, *args: Any, timeout_error_value: Any = None, **kwargs: Any
) -> Any:
    """
    Run a coroutine with a timeout, returning a default value if the timeout is exceeded.

    Args:
        coro: The coroutine function to run.
        timeout: The maximum time to wait in seconds.
        *args: Positional arguments to pass to the coroutine.
        timeout_error_value: The value to return on timeout. If None, a default dict is used.
        **kwargs: Keyword arguments to pass to the coroutine.

    Returns:
        The result of the coroutine or `timeout_error_value` on timeout.
    """
    # Set a default return value for timeout cases if none is provided
    if timeout_error_value is None:
        timeout_error_value = {"error": 0.0, "timeout": True}

    try:
        # Use asyncio.wait_for to run the coroutine with a specified timeout
        return await asyncio.wait_for(coro(*args, **kwargs), timeout=timeout)
    except asyncio.TimeoutError:
        # If the timeout is reached, log a warning and return the default value
        logger.warning(f"Operation timed out after {timeout}s")
        return timeout_error_value


async def run_sync_with_timeout(
    func: Callable, timeout: float, *args: Any, timeout_error_value: Any = None, **kwargs: Any
) -> Any:
    """
    Run a synchronous function in an executor with a timeout.

    Args:
        func: The synchronous (blocking) function to run.
        timeout: The maximum time to wait in seconds.
        *args: Positional arguments to pass to the function.
        timeout_error_value: The value to return on timeout. If None, a default dict is used.
        **kwargs: Keyword arguments to pass to the function.

    Returns:
        The result of the function or `timeout_error_value` on timeout.
    """
    # Set a default return value for timeout cases if none is provided
    if timeout_error_value is None:
        timeout_error_value = {"error": 0.0, "timeout": True}

    try:
        # Get the current event loop
        loop = asyncio.get_event_loop()
        # Schedule the synchronous function to run in the default thread pool executor
        task = loop.run_in_executor(None, functools.partial(func, *args, **kwargs))
        # Wait for the task to complete, but with a timeout
        return await asyncio.wait_for(task, timeout=timeout)
    except asyncio.TimeoutError:
        # If the timeout is reached, log a warning and return the default value
        logger.warning(f"Sync operation timed out after {timeout}s")
        return timeout_error_value


async def gather_with_concurrency(
    n: int, *tasks: asyncio.Future, return_exceptions: bool = False
) -> List[Any]:
    """
    Run a collection of tasks with a limit on how many can run concurrently.

    Args:
        n: The maximum number of tasks to run at the same time.
        *tasks: The asyncio tasks or futures to run.
        return_exceptions: If True, exceptions are returned as results instead of being raised.

    Returns:
        A list of the results from the completed tasks.
    """
    # Create a semaphore that will allow only 'n' concurrent acquisitions
    semaphore = asyncio.Semaphore(n)

    # Define a helper coroutine that wraps a task with the semaphore
    async def sem_task(task: asyncio.Future) -> Any:
        # This 'async with' block will wait until the semaphore has a free slot
        async with semaphore:
            # Once a slot is acquired, await the actual task
            return await task
        # When the block is exited, the semaphore slot is automatically released

    # Use asyncio.gather to run all the wrapped tasks concurrently
    return await asyncio.gather(
        *(sem_task(task) for task in tasks), return_exceptions=return_exceptions
    )


async def retry_async(
    coro: Callable,
    *args: Any,
    retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: Union[Exception, tuple] = Exception,
    **kwargs: Any,
) -> Any:
    """
    Retry an async function with exponential backoff on failure.

    Args:
        coro: The coroutine function to retry.
        *args: Positional arguments for the coroutine.
        retries: Maximum number of retry attempts.
        delay: Initial delay between retries in seconds.
        backoff: Multiplier for the delay after each retry (e.g., 2.0 for doubling).
        exceptions: The specific exception or tuple of exceptions to catch and trigger a retry.
        **kwargs: Keyword arguments for the coroutine.

    Returns:
        The result of the coroutine if it succeeds.

    Raises:
        The last exception caught if all retries fail.
    """
    last_exception = None
    current_delay = delay

    # Loop for the initial attempt plus the number of retries
    for i in range(retries + 1):
        try:
            # Attempt to run the coroutine and return its result on success
            return await coro(*args, **kwargs)
        except exceptions as e:
            # If a specified exception occurs, store it
            last_exception = e
            # If there are retries left
            if i < retries:
                logger.warning(
                    f"Retry {i+1}/{retries} failed with {type(e).__name__}: {str(e)}. "
                    f"Retrying in {current_delay:.2f}s..."
                )
                # Wait for the current delay period
                await asyncio.sleep(current_delay)
                # Increase the delay for the next potential retry
                current_delay *= backoff
            else:
                # If all retries have been used, log an error
                logger.error(
                    f"All {retries+1} attempts failed. Last error: {type(e).__name__}: {str(e)}"
                )

    # If the loop finishes without a successful return, raise the last exception
    if last_exception:
        raise last_exception

    # This line should theoretically never be reached if retries >= 0
    return None


class TaskPool:
    """
    A simple task pool for managing and limiting concurrent asyncio tasks.
    """

    def __init__(self, max_concurrency: int = 10):
        """Initializes the task pool with a concurrency limit."""
        self.max_concurrency = max_concurrency
        # The semaphore is initialized lazily to ensure it's created within a running event loop
        self._semaphore: Optional[asyncio.Semaphore] = None
        # A list to keep track of currently running tasks
        self.tasks: List[asyncio.Task] = []

    @property
    def semaphore(self) -> asyncio.Semaphore:
        """Lazy-initialize the semaphore when first needed."""
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_concurrency)
        return self._semaphore

    async def run(self, coro: Callable, *args: Any, **kwargs: Any) -> Any:
        """
        Run a coroutine within the pool's concurrency limit.

        Args:
            coro: The coroutine function to run.
            *args: Positional arguments for the coroutine.
            **kwargs: Keyword arguments for the coroutine.

        Returns:
            The result of the coroutine.
        """
        # Acquire the semaphore before running the coroutine
        async with self.semaphore:
            # Await the coroutine
            return await coro(*args, **kwargs)

    def create_task(self, coro: Callable, *args: Any, **kwargs: Any) -> asyncio.Task:
        """
        Create and track a task that will run in the pool.

        Args:
            coro: The coroutine function to create a task for.
            *args: Positional arguments for the coroutine.
            **kwargs: Keyword arguments for the coroutine.

        Returns:
            The created asyncio.Task object.
        """
        # Create a task that runs the coroutine through the pool's 'run' method
        task = asyncio.create_task(self.run(coro, *args, **kwargs))
        # Add the task to the tracking list
        self.tasks.append(task)
        # Add a callback to automatically remove the task from the list when it's done
        task.add_done_callback(lambda t: self.tasks.remove(t))
        return task

    async def wait_all(self) -> None:
        """Wait for all currently tracked tasks in the pool to complete."""
        if self.tasks:
            # Use asyncio.gather to wait for all tasks in the list
            await asyncio.gather(*self.tasks)

    async def cancel_all(self) -> None:
        """Cancel all currently tracked tasks in the pool."""
        # Iterate through the tasks and cancel each one
        for task in self.tasks:
            task.cancel()

        # Gather the cancelled tasks to allow them to finish their cancellation process
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)