#!/usr/bin/env python3
"""
Batch LLM Annotator for Skeleton Tokens
=======================================
Reads generated GIFs from `annotation_bone/`, sends them to Gemini 1.5 Pro,
and generates semantic annotations with outlier detection.

Usage:
    python annotation_tools_final/scripts/batch_llm_annotator.py
"""

import os
import sys
import glob
import json
import time
import argparse
import requests
import base64
import re
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# Add parent directory to path to import config
current_dir = Path(__file__).resolve().parent
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

try:
    import config
except ImportError:
    print("Error: annotation_tools_final/config.py not found.")
    sys.exit(1)

# Gemini API Endpoint
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{config.MODEL_NAME}:generateContent?key={config.API_KEY}"

def encode_image(image_path):
    """Encode image file to base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def clean_json_text(text):
    """
    Clean markdown formatting from JSON string.
    """
    # Attempt to find the first '{' and the last '}'
    start = text.find('{')
    end = text.rfind('}')
    
    if start != -1 and end != -1:
        return text[start:end+1]
    
    return text.strip()

def construct_prompt(pair_folder):
    """
    Construct the prompt and payload for Gemini API.
    Reads up to 3 GIF samples from the pair folder.
    """
    gif_files = sorted(glob.glob(os.path.join(pair_folder, "*.gif")))[:3]
    
    if not gif_files:
        return None, []

    # Prepare Image Parts
    parts = []
    
    # System Instruction (Implicit in prompt for Gemini API)
    system_prompt = """
    Role: You are an expert in biomechanics and human motion analysis.
    Task: Analyze 3 skeleton animation samples representing the SAME motion token.
    
    Objectives:
    1. Consistency Check: Do these 3 samples represent the same semantic action?
    2. Outlier Detection: Identify if any sample is significantly different (noise/dirty data).
    3. Semantic Description: Describe the pose and motion, focusing on:
       - Active joints (which part is moving)
       - Joint angles (approximate flexion/extension)
       - Relative position to body anchors (e.g., hand relative to head, hip, or chest).
    4. Label Generation: Provide a concise English label (3-5 words).
    
    Output Format: JSON only.
    {
      "consistency": "High" | "Partial" | "Low",
      "outliers": ["sample_X.gif"] (list of filenames that deviate, or empty list),
      "description": " Detailed description of the common motion pattern...",
      "short_label": "Concise Label"
    }
    """
    parts.append({"text": system_prompt})
    
    # Add Images
    for gif_path in gif_files:
        filename = os.path.basename(gif_path)
        b64_data = encode_image(gif_path)
        
        parts.append({"text": f"Sample: {filename}"})
        parts.append({
            "inline_data": {
                "mime_type": "image/gif",
                "data": b64_data
            }
        })

    payload = {
        "contents": [{
            "parts": parts
        }],
        "generationConfig": {
            "response_mime_type": "application/json",
            "temperature": 0.2  # Low temperature for deterministic/analytical output
        }
    }
    
    return payload, gif_files

def process_token_pair(group_name, pair_folder, output_dir):
    """
    Process a single token pair folder.
    """
    pair_name = os.path.basename(pair_folder)
    result_file = os.path.join(output_dir, f"{group_name}__{pair_name}.json")
    
    # Skip if already processed
    if os.path.exists(result_file):
        return None

    payload, gif_files = construct_prompt(pair_folder)
    if not payload:
        return {"error": "No GIFs found", "folder": pair_folder}

    # API Call with Retry Logic
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = requests.post(API_URL, json=payload, timeout=60)
            if response.status_code == 429:
                print(f"Rate limit hit, sleeping... ({attempt+1}/{max_retries})")
                time.sleep(10 * (attempt + 1))
                continue
            response.raise_for_status()
            result = response.json()

            # Extract Text content
            try:
                if 'candidates' in result and result['candidates']:
                    content_text = result['candidates'][0]['content']['parts'][0]['text']
                    
                    # Clean and Parse JSON
                    cleaned_text = clean_json_text(content_text)
                    try:
                        parsed_json = json.loads(cleaned_text)
                    except json.JSONDecodeError as je:
                        print(f"JSON Decode Error for {pair_name}: {je}")
                        print(f"Raw text was: {content_text[:200]}...")
                        # print(f"Cleaned text was: {cleaned_text[:200]}...")
                        raise je

                    # Add metadata
# ...
                final_output = {
                    "group": group_name,
                    "pair_id": pair_name,
                    "samples": [os.path.basename(g) for g in gif_files],
                    "annotation": parsed_json
                }
                
                # Save Individual JSON
                with open(result_file, 'w') as f:
                    json.dump(final_output, f, indent=2)
                
                print(f"Saved: {result_file}")
                return final_output
                
            except (KeyError, json.JSONDecodeError) as e:
                print(f"Parsing Error {pair_name}: {e}")
                if attempt == max_retries - 1:
                    print(f"FAILED {pair_name} Full Response: {result}")
                    return {"error": "Parsing Failed", "raw_response": str(result)}
                    
        except requests.exceptions.RequestException as e:
            print(f"API Error {pair_name}: {e}")
            time.sleep(2 * (attempt + 1)) # Exponential backoff
            if attempt == max_retries - 1:
                return {"error": str(e), "folder": pair_folder}

    return {"error": "Max retries reached"}

def main():
    parser = argparse.ArgumentParser(description='Batch LLM Annotator')
    parser.add_argument('--input_root', type=str, default='annotation_bone', help='Root dir containing generated GIFs')
    parser.add_argument('--output_dir', type=str, default='annotation_tools_final/raw_responses', help='Dir to save JSON responses')
    parser.add_argument('--workers', type=int, default=1, help='Number of parallel threads (Limit by API quota)')
    parser.add_argument('--part', type=str, default=None, help='Specific body part to process (e.g. Head_Spine)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    # Scan for all pair folders
    # Structure: annotation_bone/GroupName/Pair_X_Y_Count_Z/...
    tasks = []
    
    if args.part:
        group_dirs = [os.path.join(args.input_root, args.part)]
    else:
        group_dirs = glob.glob(os.path.join(args.input_root, "*"))

    for group_dir in group_dirs:
        if not os.path.isdir(group_dir): continue
        group_name = os.path.basename(group_dir)
        
        pair_folders = glob.glob(os.path.join(group_dir, "Pair_*"))
        for pair_folder in pair_folders:
            tasks.append((group_name, pair_folder))

    print(f"Found {len(tasks)} token pairs to annotate.")
    
    # Process with ThreadPool
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_token_pair, group, folder, args.output_dir): (group, folder) for group, folder in tasks}
        
        for future in tqdm(futures, total=len(tasks), desc="Annotating"):
            res = future.result()
            if res:
                results.append(res)
                # Rate limit handling (Basic)
                # Gemini free tier has limits, sleep slightly
                time.sleep(2) 

    print("Processing complete.")

if __name__ == "__main__":
    main()
