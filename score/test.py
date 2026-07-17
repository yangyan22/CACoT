import sys
from score import Score

"""
Usage: python test.py <path_to_parent_directory>

This script scores the results in the specified directory.
The path should point to the parent directory of the 'result' folder.
Example: folder/result, then `python test.py folder`
"""

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python test.py <path_to_result_parent_directory>")
        print("The path should point to the parent directory of the 'result' folder.")
        sys.exit(1)
    
    folder_path = sys.argv[1]
    print(f"Scoring folder: {folder_path}")
    Score.scoreByFolder(folder_path)