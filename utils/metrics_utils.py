"""
Safe calculation utilities for metrics containing mixed data types.
This module provides functions to safely perform arithmetic on metric dictionaries
that may contain non-numeric values (e.g., strings, booleans), preventing crashes
and ensuring stable calculations.
"""

# Import typing for type hinting
from typing import Any, Dict, List, Optional


def safe_numeric_average(metrics: Dict[str, Any]) -> float:
    """
    Calculate the average of numeric values in a metrics dictionary,
    safely ignoring non-numeric values like strings.

    Args:
        metrics: A dictionary of metric names to values.

    Returns:
        The average of all numeric values, or 0.0 if no numeric values are found.
    """
    # If the dictionary is empty, return 0.0 to avoid division by zero.
    if not metrics:
        return 0.0

    # Initialize a list to store valid numeric values found in the dictionary.
    numeric_values = []
    # Iterate through all values in the input dictionary.
    for value in metrics.values():
        # Check if the value is an integer or a float.
        if isinstance(value, (int, float)):
            try:
                # Convert the value to a float to handle integers and floats uniformly.
                float_val = float(value)
                # Check for NaN (Not a Number), as NaN != NaN is a unique property.
                # This ensures that NaN values are not included in the calculation.
                if not (float_val != float_val):
                    numeric_values.append(float_val)
            except (ValueError, TypeError, OverflowError):
                # If conversion to float fails for any reason, skip this value.
                continue

    # If no valid numeric values were found, return 0.0.
    if not numeric_values:
        return 0.0

    # Calculate and return the average of the collected numeric values.
    return sum(numeric_values) / len(numeric_values)


def safe_numeric_sum(metrics: Dict[str, Any]) -> float:
    """
    Calculate the sum of numeric values in a metrics dictionary,
    safely ignoring non-numeric values like strings.

    Args:
        metrics: A dictionary of metric names to values.

    Returns:
        The sum of all numeric values, or 0.0 if no numeric values are found.
    """
    # If the dictionary is empty, the sum is 0.0.
    if not metrics:
        return 0.0

    # Initialize a running sum.
    numeric_sum = 0.0
    # Iterate through all values in the input dictionary.
    for value in metrics.values():
        # Check if the value is an integer or a float.
        if isinstance(value, (int, float)):
            try:
                # Convert the value to a float.
                float_val = float(value)
                # Check for and exclude NaN values.
                if not (float_val != float_val):
                    # Add the valid numeric value to the running sum.
                    numeric_sum += float_val
            except (ValueError, TypeError, OverflowError):
                # Skip any value that cannot be converted to a float.
                continue

    # Return the final sum.
    return numeric_sum


def get_fitness_score(
    metrics: Dict[str, Any], feature_dimensions: Optional[List[str]] = None
) -> float:
    """
    Calculate the fitness score from a metrics dictionary, giving priority to 'combined_score'
    and excluding MAP-Elites feature dimensions from the fallback average calculation.

    This ensures that metrics used for diversity (features) do not pollute the
    fitness score used for selection pressure.

    Args:
        metrics: The dictionary of all metrics from an evaluation.
        feature_dimensions: A list of metric names that are used as MAP-Elites
                            feature dimensions and should be excluded from fitness.

    Returns:
        The calculated fitness score.
    """
    # If there are no metrics, fitness is 0.0.
    if not metrics:
        return 0.0

    # Priority 1: Always prefer 'combined_score' if it exists and is numeric.
    if "combined_score" in metrics:
        try:
            # Attempt to convert it to a float and return it.
            return float(metrics["combined_score"])
        except (ValueError, TypeError):
            # If 'combined_score' is not a valid number, fall through to the next logic.
            pass

    # Priority 2: If 'combined_score' is not available, average only non-feature metrics.
    # Initialize the list of feature dimensions to an empty list if not provided.
    feature_dimensions = feature_dimensions or []
    # Create a new dictionary to hold only the metrics relevant to fitness.
    fitness_metrics = {}

    for key, value in metrics.items():
        # Exclude metrics that are designated as MAP-Elites feature dimensions.
        if key not in feature_dimensions:
            # Check if the value is numeric.
            if isinstance(value, (int, float)):
                try:
                    # Convert to float and check for NaN.
                    float_val = float(value)
                    if not (float_val != float_val):
                        fitness_metrics[key] = float_val
                except (ValueError, TypeError, OverflowError):
                    # Skip values that can't be converted.
                    continue

    # If, after filtering, no fitness-related metrics are left,
    # fall back to averaging ALL numeric metrics for backward compatibility.
    if not fitness_metrics:
        return safe_numeric_average(metrics)

    # Return the average of the filtered, fitness-only metrics.
    return safe_numeric_average(fitness_metrics)


def format_feature_coordinates(metrics: Dict[str, Any], feature_dimensions: List[str]) -> str:
    """
    Format the feature coordinates (values of MAP-Elites dimensions) for display in prompts.

    Args:
        metrics: The dictionary of all metrics from an evaluation.
        feature_dimensions: A list of metric names that are the MAP-Elites feature dimensions.

    Returns:
        A formatted string showing the feature coordinates (e.g., "complexity=120.00, diversity=0.54").
    """
    # Initialize a list to hold the formatted "feature=value" strings.
    feature_values = []
    # Iterate through the specified feature dimensions.
    for dim in feature_dimensions:
        # Check if the metric exists in the current program's metrics.
        if dim in metrics:
            value = metrics[dim]
            # Check if the value is numeric.
            if isinstance(value, (int, float)):
                try:
                    float_val = float(value)
                    # Check for NaN.
                    if not (float_val != float_val):
                        # Format numeric features with two decimal places.
                        feature_values.append(f"{dim}={float_val:.2f}")
                except (ValueError, TypeError, OverflowError):
                    # If formatting fails, use the raw value.
                    feature_values.append(f"{dim}={value}")
            else:
                # If the feature value is not numeric (e.g., a string category), use it directly.
                feature_values.append(f"{dim}={value}")

    # If no valid feature coordinates were found, return an empty string.
    if not feature_values:
        return ""

    # Join the formatted parts with a comma and space.
    return ", ".join(feature_values)