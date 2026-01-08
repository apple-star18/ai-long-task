"""
Utilities for exporting evolution traces to various formats
"""

# Import standard library modules
import json # For serializing Python objects to JSON strings and vice-versa
import logging # For logging information and errors
import time # For timestamping exports
from pathlib import Path # For object-oriented filesystem paths
from typing import Any, Dict, List, Optional, Union # For type hinting

# Initialize a logger for this module
logger = logging.getLogger(__name__)


def export_traces_jsonl(
    traces: List[Any], output_path: Union[str, Path], compress: bool = False
) -> None:
    """
    Export traces to JSONL format (one JSON object per line).

    Args:
        traces: A list of trace objects that have a to_dict() method or are already dicts.
        output_path: The path where the JSONL file will be saved.
        compress: If True, the output file will be compressed with gzip.
    """
    # Convert the output path to a Path object for consistent handling
    output_path = Path(output_path)
    # Ensure the parent directory of the output file exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Determine whether to use gzip based on the compress flag
    if compress:
        # Import the gzip library only if needed
        import gzip

        # If the output path doesn't already end with .gz, add it
        if not output_path.suffix == ".gz":
            output_path = output_path.with_suffix(output_path.suffix + ".gz")
        # Set the function to open the file to gzip.open
        open_func = gzip.open
        # Set the file mode to 'wt' (write text) for gzipped files
        mode = "wt"
    else:
        # Use the standard built-in open function
        open_func = open
        # Set the file mode to 'w' (write) for regular text files
        mode = "w"

    # Open the file using the selected function and mode
    with open_func(output_path, mode) as f:
        # Iterate over each trace in the list
        for trace in traces:
            # Convert the trace object to a dictionary if it has a to_dict() method, otherwise use it as is
            trace_dict = trace.to_dict() if hasattr(trace, "to_dict") else trace
            # Serialize the dictionary to a JSON string and write it to the file
            json.dump(trace_dict, f)
            # Write a newline character to separate JSON objects, adhering to the JSONL format
            f.write("\n")

    # Log a confirmation message with the number of traces and the output path
    logger.info(f"Exported {len(traces)} traces to {output_path}")


def export_traces_json(
    traces: List[Any], output_path: Union[str, Path], metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Export traces to a single JSON file with a metadata wrapper.

    Args:
        traces: A list of trace objects.
        output_path: The path where the JSON file will be saved.
        metadata: Optional dictionary of metadata to include in the output file.
    """
    # Convert the output path to a Path object
    output_path = Path(output_path)
    # Ensure the parent directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert all trace objects in the list to dictionaries
    trace_dicts = []
    for trace in traces:
        if hasattr(trace, "to_dict"):
            trace_dicts.append(trace.to_dict())
        else:
            trace_dicts.append(trace)

    # Build the final output structure containing metadata and the list of traces
    output_data = {"metadata": metadata or {}, "traces": trace_dicts}

    # Add default metadata if not already present
    output_data["metadata"].setdefault("total_traces", len(trace_dicts))
    output_data["metadata"].setdefault("exported_at", time.time())

    # Open the file in write mode
    with open(output_path, "w") as f:
        # Serialize the entire data structure to the JSON file with an indent for readability
        json.dump(output_data, f, indent=2)

    # Log a confirmation message
    logger.info(f"Exported {len(traces)} traces to {output_path}")


def export_traces_hdf5(
    traces: List[Any], output_path: Union[str, Path], metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Export traces to HDF5 format, which is efficient for large numerical datasets.

    Args:
        traces: A list of trace objects.
        output_path: The path where the HDF5 file will be saved.
        metadata: Optional dictionary of metadata.
    """
    try:
        # Import h5py and numpy, which are required for HDF5 operations
        import h5py
        import numpy as np
    except ImportError:
        # If the libraries are not installed, log an error and raise an exception
        logger.error("h5py is required for HDF5 export. Install with: pip install h5py")
        raise ImportError("h5py not installed")

    # Convert output path to Path object and ensure parent directory exists
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Open an HDF5 file in write mode
    with h5py.File(output_path, "w") as f:
        # Create groups within the HDF5 file to organize data
        traces_group = f.create_group("traces")
        meta_group = f.create_group("metadata")

        # Add metadata to the 'metadata' group's attributes
        if metadata:
            for key, value in metadata.items():
                # Store simple data types directly as attributes
                if isinstance(value, (str, int, float, bool)):
                    meta_group.attrs[key] = value
                else:
                    # Store complex types (like dicts or lists) as JSON strings
                    meta_group.attrs[key] = json.dumps(value)

        # Add default metadata attributes
        meta_group.attrs["total_traces"] = len(traces)
        meta_group.attrs["exported_at"] = time.time()

        # Iterate through each trace and add it to the 'traces' group
        for i, trace in enumerate(traces):
            # Convert trace object to a dictionary
            trace_dict = trace.to_dict() if hasattr(trace, "to_dict") else trace
            # Create a new subgroup for each individual trace, named sequentially
            trace_group = traces_group.create_group(f"trace_{i:06d}")

            # Iterate through the key-value pairs of the trace dictionary
            for key, value in trace_dict.items():
                # Skip None values
                if value is None:
                    continue

                # Handle dictionaries: store as a JSON string attribute
                if isinstance(value, dict):
                    trace_group.attrs[key] = json.dumps(value)
                # Handle lists: try to convert to a NumPy array and store as a dataset
                elif isinstance(value, list):
                    try:
                        arr = np.array(value)
                        trace_group.create_dataset(key, data=arr)
                    except (ValueError, TypeError):
                        # If conversion to array fails (e.g., list of mixed types), store as JSON string
                        trace_group.attrs[key] = json.dumps(value)
                # Handle strings: store as an attribute
                elif isinstance(value, str):
                    trace_group.attrs[key] = value
                # Handle simple scalar types: store as attributes
                elif isinstance(value, (int, float, bool)):
                    trace_group.attrs[key] = value
                else:
                    # For any other types, fall back to storing as a JSON string
                    trace_group.attrs[key] = json.dumps(value)

    # Log a confirmation message
    logger.info(f"Exported {len(traces)} traces to {output_path}")


def append_trace_jsonl(trace: Any, output_path: Union[str, Path], compress: bool = False) -> None:
    """
    Append a single trace to a JSONL file, useful for streaming data.

    Args:
        trace: A single trace object.
        output_path: The path to the JSONL file.
        compress: If True, the file is assumed to be gzipped.
    """
    # Convert path to a Path object
    output_path = Path(output_path)

    # Determine open function and mode based on compression flag
    if compress:
        import gzip
        # Ensure file has .gz extension
        if not output_path.suffix == ".gz":
            output_path = output_path.with_suffix(output_path.suffix + ".gz")
        open_func = gzip.open
        # Use 'at' (append text) mode for gzipped files
        mode = "at"
    else:
        open_func = open
        # Use 'a' (append) mode for regular text files
        mode = "a"

    # Convert the trace to a dictionary
    trace_dict = trace.to_dict() if hasattr(trace, "to_dict") else trace

    # Open the file in append mode and write the new trace
    with open_func(output_path, mode) as f:
        json.dump(trace_dict, f)
        f.write("\n")


def load_traces_jsonl(input_path: Union[str, Path], compress: bool = False) -> List[Dict[str, Any]]:
    """
    Load traces from a JSONL file.

    Args:
        input_path: The path to the JSONL file.
        compress: If True, the file is assumed to be gzipped.

    Returns:
        A list of trace dictionaries.
    """
    # Convert path to Path object
    input_path = Path(input_path)

    # Determine open function and mode based on compression flag or file extension
    if compress or input_path.suffix == ".gz":
        import gzip
        open_func = gzip.open
        # Use 'rt' (read text) mode for gzipped files
        mode = "rt"
    else:
        open_func = open
        # Use 'r' (read) mode for regular text files
        mode = "r"

    # Initialize a list to hold the loaded traces
    traces = []
    # Open the file for reading
    with open_func(input_path, mode) as f:
        # Read the file line by line
        for line in f:
            # If the line is not empty after stripping whitespace
            if line.strip():
                # Parse the JSON object from the line and append to the list
                traces.append(json.loads(line))

    # Return the list of traces
    return traces


def load_traces_json(input_path: Union[str, Path]) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Load traces and metadata from a single JSON file.

    Args:
        input_path: The path to the JSON file.

    Returns:
        A tuple containing (list of trace dictionaries, metadata dictionary).
    """
    # Open the file in read mode
    with open(input_path, "r") as f:
        # Load the entire JSON structure from the file
        data = json.load(f)

    # Extract the 'traces' list, defaulting to an empty list if not found
    traces = data.get("traces", [])
    # Extract the 'metadata' dictionary, defaulting to an empty dict if not found
    metadata = data.get("metadata", {})

    # Return the traces and metadata
    return traces, metadata


def load_traces_hdf5(input_path: Union[str, Path]) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Load traces and metadata from an HDF5 file.

    Args:
        input_path: The path to the HDF5 file.

    Returns:
        A tuple containing (list of trace dictionaries, metadata dictionary).
    """
    try:
        # Import h5py, required for this function
        import h5py
    except ImportError:
        logger.error("h5py is required for HDF5 loading. Install with: pip install h5py")
        raise ImportError("h5py not installed")

    # Initialize empty containers for traces and metadata
    traces = []
    metadata = {}

    # Open the HDF5 file in read mode
    with h5py.File(input_path, "r") as f:
        # Load metadata from the 'metadata' group's attributes
        if "metadata" in f:
            meta_group = f["metadata"]
            for key in meta_group.attrs:
                value = meta_group.attrs[key]
                # Try to parse attributes that are JSON strings back into Python objects
                if isinstance(value, str) and value.startswith("{"):
                    try:
                        metadata[key] = json.loads(value)
                    except json.JSONDecodeError:
                        metadata[key] = value
                else:
                    metadata[key] = value

        # Load traces from the 'traces' group
        if "traces" in f:
            traces_group = f["traces"]
            # Iterate through sorted trace group names to maintain order
            for trace_name in sorted(traces_group.keys()):
                trace_group = traces_group[trace_name]
                trace_dict = {}

                # Load attributes from the trace group
                for key in trace_group.attrs:
                    value = trace_group.attrs[key]
                    # Try to parse JSON strings back into Python objects
                    if isinstance(value, str) and (value.startswith("{") or value.startswith("[")):
                        try:
                            trace_dict[key] = json.loads(value)
                        except json.JSONDecodeError:
                            trace_dict[key] = value
                    else:
                        trace_dict[key] = value

                # Load datasets from the trace group (e.g., numpy arrays)
                for key in trace_group.keys():
                    dataset = trace_group[key]
                    # Convert the dataset back to a Python list
                    trace_dict[key] = dataset[...].tolist()

                # Append the reconstructed dictionary to the list of traces
                traces.append(trace_dict)

    # Return the traces and metadata
    return traces, metadata


def export_traces(
    traces: List[Any],
    output_path: Union[str, Path],
    format: str = "jsonl",
    compress: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    A high-level wrapper to export traces to a specified format.

    Args:
        traces: A list of trace objects.
        output_path: The path to save the file.
        format: The desired output format ('jsonl', 'json', 'hdf5').
        compress: If True, compress the output (currently for jsonl only).
        metadata: Optional metadata (for json and hdf5 formats only).
    """
    # Normalize format string to lowercase
    format = format.lower()

    # Dispatch to the appropriate export function based on the format
    if format == "jsonl":
        export_traces_jsonl(traces, output_path, compress=compress)
    elif format == "json":
        export_traces_json(traces, output_path, metadata=metadata)
    elif format == "hdf5":
        export_traces_hdf5(traces, output_path, metadata=metadata)
    else:
        # Raise an error for unsupported formats
        raise ValueError(f"Unsupported format: {format}. Use 'jsonl', 'json', or 'hdf5'")


def load_traces(
    input_path: Union[str, Path], format: Optional[str] = None
) -> Union[List[Dict[str, Any]], tuple[List[Dict[str, Any]], Dict[str, Any]]]:
    """
    Load traces from a file, auto-detecting the format if not specified.

    Args:
        input_path: The path to the file.
        format: Optional format ('jsonl', 'json', 'hdf5'). Auto-detected if None.

    Returns:
        For JSONL: A list of trace dictionaries.
        For JSON/HDF5: A tuple containing (list of traces, metadata dictionary).
    """
    # Convert input path to a Path object
    input_path = Path(input_path)

    # Auto-detect format from the file extension if format is not provided
    if format is None:
        if input_path.suffix in [".jsonl", ".gz"]:
            format = "jsonl"
        elif input_path.suffix == ".json":
            format = "json"
        elif input_path.suffix in [".h5", ".hdf5"]:
            format = "hdf5"
        else:
            # If extension is ambiguous, try to detect from file content
            with open(input_path, "rb") as f:
                first_bytes = f.read(10)
                # Check for HDF5 magic number
                if first_bytes.startswith(b"\x89HDF"):
                    format = "hdf5"
                # Check if it starts with a JSON object
                elif first_bytes.startswith(b"{"):
                    # Could be JSON or JSONL, check for newlines followed by JSON objects
                    f.seek(0)
                    content = f.read(1000)
                    if b"\n{" in content or b"\n[" in content:
                        format = "jsonl"
                    else:
                        format = "json"
                else:
                    # Default assumption for unknown text files
                    format = "jsonl"

    # Normalize format string
    format = format.lower()

    # Dispatch to the appropriate load function
    if format == "jsonl":
        return load_traces_jsonl(input_path, compress=input_path.suffix == ".gz")
    elif format == "json":
        return load_traces_json(input_path)
    elif format == "hdf5":
        return load_traces_hdf5(input_path)
    else:
        # Raise an error for unsupported formats
        raise ValueError(f"Unsupported format: {format}")