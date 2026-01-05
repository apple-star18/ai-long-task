"""
Utility functions for formatting output for logging and display.
"""

# Import typing for type hinting
from typing import Any, Dict


def format_metrics_safe(metrics: Dict[str, Any]) -> str:
    """
    Safely format a metrics dictionary for logging, handling both numeric and string values.

    Args:
        metrics: A dictionary of metric names to their values (e.g., {"score": 0.95, "status": "success"}).

    Returns:
        A formatted string representation of the metrics (e.g., "score=0.9500, status=success").
    """
    # If the metrics dictionary is empty, return an empty string.
    if not metrics:
        return ""

    # Initialize a list to hold the formatted "key=value" strings.
    formatted_parts = []
    # Iterate over each key-value pair in the metrics dictionary.
    for name, value in metrics.items():
        # Check if the value is a numeric type (integer or float).
        if isinstance(value, (int, float)):
            try:
                # Attempt to format numeric values with 4 decimal places for consistency.
                formatted_parts.append(f"{name}={value:.4f}")
            except (ValueError, TypeError):
                # If formatting fails (unlikely for standard numbers), fall back to a simple string representation.
                formatted_parts.append(f"{name}={value}")
        else:
            # For non-numeric values (like strings or booleans), just use their string representation.
            formatted_parts.append(f"{name}={value}")

    # Join all the formatted parts with a comma and a space, and return the final string.
    return ", ".join(formatted_parts)


def format_improvement_safe(parent_metrics: Dict[str, Any], child_metrics: Dict[str, Any]) -> str:
    """
    Safely calculates and formats the improvement (delta) between parent and child metrics for logging.

    Args:
        parent_metrics: A dictionary of the parent program's metrics.
        child_metrics: A dictionary of the child program's metrics.

    Returns:
        A formatted string showing the change for each common numeric metric (e.g., "score=+0.1000, latency=-0.0500").
    """
    # If either metrics dictionary is empty, no comparison can be made, so return an empty string.
    if not parent_metrics or not child_metrics:
        return ""

    # Initialize a list to hold the formatted "metric=+/-delta" strings.
    improvement_parts = []
    # Iterate over the metrics of the new (child) program.
    for metric, child_value in child_metrics.items():
        # Check if the same metric exists in the parent's metrics to allow for comparison.
        if metric in parent_metrics:
            parent_value = parent_metrics[metric]
            # Only calculate the difference if both the parent and child values are numeric.
            if isinstance(child_value, (int, float)) and isinstance(parent_value, (int, float)):
                try:
                    # Calculate the difference.
                    diff = child_value - parent_value
                    # Format the difference with a sign (+/-) and 4 decimal places.
                    improvement_parts.append(f"{metric}={diff:+.4f}")
                except (ValueError, TypeError):
                    # If formatting fails for some reason, just skip this metric.
                    continue

    # Join all the formatted improvement parts with a comma and a space, and return the final string.
    return ", ".join(improvement_parts)