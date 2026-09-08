#!/usr/bin/env python3
"""
Merge Annotations Script
========================
1. Organizes raw JSON files into subdirectories by group.
2. Merges all valid JSONs into final_annotations.json.
3. Prints detailed statistics.

Usage:
    python annotation_tools_final/scripts/merge_annotations.py
"""

import os
import json
import shutil
import glob
import sys
from collections import defaultdict

RAW_DIR = "annotation_tools_final/raw_responses"
FINAL_OUTPUT = "annotation_tools_final/final_annotations.json"

def organize_raw_files():
    """Move flat files Group__Pair.json into subfolders Raw/Group/Pair.json"""
    print(">>> Organizing raw files...")
    files = glob.glob(os.path.join(RAW_DIR, "*__*.json")) # Match files with double_underscore separator
    
    moved_count = 0
    for f_path in files:
        filename = os.path.basename(f_path)
        try:
            # Parse filename: GroupName__PairName.json
            if "__" not in filename:
                continue
                
            group_name, pair_remaining = filename.split("__", 1)
            
            # Create subfolder
            group_dir = os.path.join(RAW_DIR, group_name)
            os.makedirs(group_dir, exist_ok=True)
            
            # Move file
            new_path = os.path.join(group_dir, filename) # Keep original name or rename to pair_remaining?
            # Let's clean the name too: Pair_...json
            clean_name = pair_remaining
            new_path = os.path.join(group_dir, clean_name)
            
            shutil.move(f_path, new_path)
            moved_count += 1
        except Exception as e:
            print(f"Error moving {filename}: {e}")
            
    print(f"    Moved {moved_count} files into subfolders.")

def merge_all():
    """Walk through structure and merge"""
    print("\n>>> Merging annotations...")
    
    all_data = {}
    stats = defaultdict(int)
    
    # Walk through root and all subdirectories
    for root, dirs, files in os.walk(RAW_DIR):
        for file in files:
            if not file.endswith(".json"):
                continue
                
            f_path = os.path.join(root, file)
            try:
                with open(f_path, 'r') as fp:
                    entry = json.load(fp)
                
                # Validation
                if 'group' not in entry or 'pair_id' not in entry or 'annotation' not in entry:
                    # Try to infer from filename/path if missing? 
                    # For now just warn
                    print(f"    [WARN] Skipping invalid schema: {file}")
                    continue
                
                # Check consistency
                # If consistency is Low and no description, maybe skip?
                # Currently we keep everything.
                
                group = entry['group']
                pair_id = entry['pair_id']
                
                # Construct Key: Group/PairID
                # This matches the Tokenizer expectation
                key = f"{group}/{pair_id}"
                
                all_data[key] = entry['annotation']
                stats[group] += 1
                
            except json.JSONDecodeError:
                print(f"    [ERR] Corrupt JSON: {file}")
            except Exception as e:
                print(f"    [ERR] Processing {file}: {e}")

    # Save
    with open(FINAL_OUTPUT, 'w') as f:
        json.dump(all_data, f, indent=4, sort_keys=True)
        
    print(f"\n>>> Successfully exported to {FINAL_OUTPUT}")
    print(">>> Statistics:")
    total = 0
    for group, count in sorted(stats.items()):
        print(f"    - {group:<20}: {count} samples")
        total += count
    print(f"    ==================================")
    print(f"    TOTAL                 : {total} samples")

if __name__ == "__main__":
    # 1. Organize flat files (if any exist)
    organize_raw_files()
    
    # 2. Merge everything
    merge_all()
