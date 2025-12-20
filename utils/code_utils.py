"""
Utilities for code parsing, diffing, and manipulation
"""

# Import the regular expression module
import re
# Import typing for type hinting to improve code clarity
from typing import Dict, List, Optional, Tuple, Union


def parse_evolve_blocks(code: str) -> List[Tuple[int, int, str]]:
    """
    Parse special 'evolve blocks' from code. These blocks are marked with
    '# EVOLVE-BLOCK-START' and '# EVOLVE-BLOCK-END' comments.

    Args:
        code: The source code string containing evolve blocks.

    Returns:
        A list of tuples, where each tuple is (start_line, end_line, block_content).
    """
    # Split the code into individual lines for processing
    lines = code.split("\n")
    blocks = []

    in_block = False
    start_line = -1
    block_content = []

    # Iterate through each line with its index
    for i, line in enumerate(lines):
        if "# EVOLVE-BLOCK-START" in line:
            # When a start marker is found, begin a new block
            in_block = True
            start_line = i
            block_content = []
        elif "# EVOLVE-BLOCK-END" in line and in_block:
            # When an end marker is found while in a block, finalize the block
            in_block = False
            blocks.append((start_line, i, "\n".join(block_content)))
        elif in_block:
            # If inside a block, append the current line to the block's content
            block_content.append(line)

    return blocks


def apply_diff(
    original_code: str,
    diff_text: str,
    diff_pattern: str = r"<<<<<<< SEARCH\n(.*?)=======\n(.*?)>>>>>>> REPLACE",
) -> str:
    """
    Apply a diff to the original code using the specified SEARCH/REPLACE format.

    Args:
        original_code: The original source code string.
        diff_text: The text containing one or more diff blocks.
        diff_pattern: The regex pattern to identify the SEARCH/REPLACE format.

    Returns:
        The modified code string after applying all diffs.
    """
    # Split into lines for easier processing and replacement
    original_lines = original_code.split("\n")
    result_lines = original_lines.copy()

    # Extract all diff blocks from the provided text
    diff_blocks = extract_diffs(diff_text, diff_pattern)

    # Apply each diff block sequentially
    for search_text, replace_text in diff_blocks:
        search_lines = search_text.split("\n")
        replace_lines = replace_text.split("\n")

        # Find where the search pattern starts in the current version of the code
        # We iterate through the `result_lines` which may have been modified by previous diffs
        for i in range(len(result_lines) - len(search_lines) + 1):
            # Check if the slice of lines matches the search lines exactly
            if result_lines[i : i + len(search_lines)] == search_lines:
                # If a match is found, replace that slice with the replacement lines
                result_lines[i : i + len(search_lines)] = replace_lines
                # Break after the first match to avoid applying the same diff multiple times
                break

    # Join the modified lines back into a single string
    return "\n".join(result_lines)


def extract_diffs(
    diff_text: str, diff_pattern: str = r"<<<<<<< SEARCH\n(.*?)=======\n(.*?)>>>>>>> REPLACE"
) -> List[Tuple[str, str]]:
    """
    Extract all SEARCH/REPLACE diff blocks from a given text.

    Args:
        diff_text: The text containing diff blocks.
        diff_pattern: The regex pattern for the SEARCH/REPLACE format.

    Returns:
        A list of tuples, where each tuple is (search_text, replace_text).
    """
    # Use re.findall with DOTALL flag to match across multiple lines
    diff_blocks = re.findall(diff_pattern, diff_text, re.DOTALL)
    # Strip trailing whitespace from both search and replace parts for clean matching
    return [(match[0].rstrip(), match[1].rstrip()) for match in diff_blocks]


def parse_full_rewrite(llm_response: str, language: str = "python") -> Optional[str]:
    """
    Extract a complete code block from an LLM response for a full rewrite.

    Args:
        llm_response: The full text response from the LLM.
        language: The programming language to look for in the markdown code block.

    Returns:
        The extracted code string, or None if no code block is found.
    """
    # First, try to find a code block specifically marked with the given language
    code_block_pattern = r"```" + language + r"\n(.*?)```"
    matches = re.findall(code_block_pattern, llm_response, re.DOTALL)

    if matches:
        # Return the content of the first matching block, stripped of whitespace
        return matches[0].strip()

    # Fallback: if no language-specific block is found, look for any code block
    code_block_pattern = r"```(.*?)```"
    matches = re.findall(code_block_pattern, llm_response, re.DOTALL)

    if matches:
        return matches[0].strip()

    # Final fallback: if no code blocks are found at all, return the raw response
    return llm_response


def format_diff_summary(diff_blocks: List[Tuple[str, str]]) -> str:
    """
    Create a human-readable summary of the changes in a list of diffs.

    Args:
        diff_blocks: A list of (search_text, replace_text) tuples.

    Returns:
        A formatted summary string.
    """
    summary = []

    for i, (search_text, replace_text) in enumerate(diff_blocks):
        search_lines = search_text.strip().split("\n")
        replace_lines = replace_text.strip().split("\n")

        # Create a concise summary for each diff
        if len(search_lines) == 1 and len(replace_lines) == 1:
            # If it's a single line change, show the before and after
            summary.append(f"Change {i+1}: '{search_lines[0]}' to '{replace_lines[0]}'")
        else:
            # For multi-line changes, just show the number of lines
            search_summary = (
                f"{len(search_lines)} lines" if len(search_lines) > 1 else search_lines[0]
            )
            replace_summary = (
                f"{len(replace_lines)} lines" if len(replace_lines) > 1 else replace_lines[0]
            )
            summary.append(f"Change {i+1}: Replace {search_summary} with {replace_summary}")

    return "\n".join(summary)


def calculate_edit_distance(code1: str, code2: str) -> int:
    """
    Calculate the Levenshtein edit distance between two code snippets.
    This measures the number of single-character edits (insertions, deletions,
    or substitutions) required to change one string into the other.

    Args:
        code1: The first code string.
        code2: The second code string.

    Returns:
        The integer edit distance.
    """
    if code1 == code2:
        return 0

    # A classic dynamic programming implementation of Levenshtein distance
    m, n = len(code1), len(code2)
    # Initialize DP table
    dp = [[0 for _ in range(n + 1)] for _ in range(m + 1)]

    # Base cases
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    # Fill DP table
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if code1[i - 1] == code2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,        # Deletion
                dp[i][j - 1] + 1,        # Insertion
                dp[i - 1][j - 1] + cost, # Substitution
            )

    return dp[m][n]


def extract_code_language(code: str) -> str:
    """
    Try to determine the programming language of a code snippet using simple heuristics.

    Args:
        code: The code snippet string.

    Returns:
        A string representing the detected language (e.g., "python") or "unknown".
    """
    # Look for common language-specific keywords or patterns at the start of lines
    if re.search(r"^(import|from|def|class)\s", code, re.MULTILINE):
        return "python"
    elif re.search(r"^(package|import java|public class)", code, re.MULTILINE):
        return "java"
    elif re.search(r"^(#include|int main|void main)", code, re.MULTILINE):
        return "cpp"
    elif re.search(r"^(function|var|let|const|console\.log)", code, re.MULTILINE):
        return "javascript"
    elif re.search(r"^(module|fn|let mut|impl)", code, re.MULTILINE):
        return "rust"
    elif re.search(r"^(SELECT|CREATE TABLE|INSERT INTO)", code, re.MULTILINE):
        return "sql"

    # If no specific patterns are matched, return "unknown"
    return "unknown"