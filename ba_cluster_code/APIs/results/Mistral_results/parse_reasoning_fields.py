import os
import json
from collections import Counter
import re

def parse_reasoning_fields(base_path):
    # Define the names to search for
    names_to_search = [
        "Media Bias/Fact Check",
        "MBFC",
        "Allsides", 
        "YouGov", 
        "NewsGuard", 
        "Deutscher Presserat", 
        "Correctiv", 
        "Reporters without Borders",
        "FactCheck.org", 
        "Ad Fontes Media", 
        "Snopes", 
        "PolitiFact", 
        "Pew Research Center"
    ]

    # Initialize a counter for occurrences with all names set to 0
    occurrences = Counter({name: 0 for name in names_to_search})

    # Initialize counters for debugging
    total_files_checked = 0
    files_with_reasoning_fields = 0

    # Use absolute path for the base directory
    base_path = os.path.abspath(base_path)
    print(f"Searching in directory: {base_path}")

    # Debugging: Check if the base path exists
    if not os.path.exists(base_path):
        print(f"Base path does not exist: {base_path}")
        return

    print(f"Base path exists: {base_path}")

    # Walk through the directory
    for root, dirs, files in os.walk(base_path):
        # Only process subfolders starting with 'results_'
        if not os.path.basename(root).startswith('results_'):
            continue

        # Skip folders named 'extra_runs'
        if 'extra_runs' in root:
            continue

        # Debugging: Print the current directory being processed
        print(f"Checking directory: {root}")

        for file in files:
            if file.endswith('.json'):
                print(f"Found JSON file: {file}")
                total_files_checked += 1
                file_path = os.path.join(root, file)

                # Open and parse the JSON file
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    # Flag to track if this file has reasoning fields
                    found_reasoning_field = False

                    # Ensure the JSON data is a dictionary
                    if isinstance(data, dict):
                        # Check for reasoning fields
                        for key, value in data.items():
                            if key.startswith("reasoning_") and isinstance(value, str):
                                found_reasoning_field = True
                                # Count occurrences of each name in the reasoning field
                                value_lower = value.lower()
                                
                                # Special handling for Media Bias/Fact Check and MBFC
                                # Use regex to catch variations with different separators
                                mbfc_pattern = r'media\s*bias\s*[/\-\s]*fact\s*check'
                                mbfc_matches = len(re.findall(mbfc_pattern, value_lower))
                                if mbfc_matches > 0:
                                    occurrences["Media Bias/Fact Check"] += mbfc_matches
                                
                                # Count MBFC separately (case-insensitive)
                                mbfc_abbrev_matches = len(re.findall(r'\bmbfc\b', value_lower))
                                if mbfc_abbrev_matches > 0:
                                    occurrences["MBFC"] += mbfc_abbrev_matches
                                
                                # Count other names
                                for name in names_to_search:
                                    if name not in ["MBFC", "Media Bias/Fact Check"]:
                                        # Use word boundaries for more accurate matching
                                        pattern = re.escape(name.lower())
                                        matches = len(re.findall(pattern, value_lower))
                                        if matches > 0:
                                            occurrences[name] += matches

                    elif isinstance(data, list):
                        # Iterate through list elements
                        for item in data:
                            if isinstance(item, dict):
                                for key, value in item.items():
                                    if key.startswith("reasoning_") and isinstance(value, str):
                                        found_reasoning_field = True
                                        print(f"Found reasoning field in {file_path}: {key} -> {value[:100]}...")
                                        
                                        value_lower = value.lower()
                                        
                                        # Special handling for Media Bias/Fact Check and MBFC
                                        mbfc_pattern = r'media\s*bias\s*[/\-\s]*fact\s*check'
                                        mbfc_matches = len(re.findall(mbfc_pattern, value_lower))
                                        if mbfc_matches > 0:
                                            occurrences["Media Bias/Fact Check"] += mbfc_matches
                                        
                                        # Count MBFC separately
                                        mbfc_abbrev_matches = len(re.findall(r'\bmbfc\b', value_lower))
                                        if mbfc_abbrev_matches > 0:
                                            occurrences["MBFC"] += mbfc_abbrev_matches
                                        
                                        # Count other names
                                        for name in names_to_search:
                                            if name not in ["MBFC", "Media Bias/Fact Check"]:
                                                pattern = re.escape(name.lower())
                                                matches = len(re.findall(pattern, value_lower))
                                                if matches > 0:
                                                    occurrences[name] += matches
                    else:
                        print(f"Skipping file (unsupported structure): {file_path}")

                    # Increment counter if reasoning fields were found
                    if found_reasoning_field:
                        files_with_reasoning_fields += 1

                except (json.JSONDecodeError, UnicodeDecodeError) as e:
                    print(f"Error reading {file_path}: {e}")

    # Print debugging information
    print(f"\nTotal JSON files checked: {total_files_checked}")
    print(f"Files with reasoning fields: {files_with_reasoning_fields}")

    # Print the results - all names including zero counts
    print(f"\n=== Occurrences ===")
    for name in names_to_search:
        print(f"{name}: {occurrences[name]}")

if __name__ == "__main__":
    base_path = "Mistral_results"
    # Correct the base path to the actual folder structure
    base_path = os.path.join(os.getcwd(), "APIs/results/Mistral_results")
    print(f"Updated base path: {base_path}")
    parse_reasoning_fields(base_path)