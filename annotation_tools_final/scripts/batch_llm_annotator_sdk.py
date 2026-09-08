#!/usr/bin/env python3
"""
Batch LLM Annotator for Skeleton Tokens (SDK Version)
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
import re
import io
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

import google.generativeai as genai
from google.api_core import exceptions

# Add parent directory to path to import config
current_dir = Path(__file__).resolve().parent
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

try:
    import config
except ImportError:
    print("Error: annotation_tools_final/config.py not found.")
    sys.exit(1)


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

def process_token_pair(group_name, pair_folder, output_dir, model, delay=0):
    """
    Process a single token pair folder using SDK.
    """
    # Enforce rate limiting delay before starting
    if delay > 0:
        time.sleep(delay)

    pair_name = os.path.basename(pair_folder)
    result_file = os.path.join(output_dir, f"{group_name}__{pair_name}.json")
    
    # Skip if already processed
    if os.path.exists(result_file):
        return None

    # Reduced to 1 sample to minimize token usage and avoid TPM limits
    gif_files = sorted(glob.glob(os.path.join(pair_folder, "*.gif")))[:1]
    if not gif_files:
        return {"error": "No GIFs found", "folder": pair_folder}
        
    print(f"Processing {pair_name} with {len(gif_files)} sample...")

    # Prepare Prompt Parts
    parts = []
    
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
    parts.append(system_prompt)
    
    # Add Images (Convert GIF frames to JPEGs to avoid MIME type issues and reduce size)
    for gif_path in gif_files:
        filename = os.path.basename(gif_path)
        parts.append(f"Sample: {filename}")
        
        try:
            with Image.open(gif_path) as img:
                # Extract 4 evenly spaced frames to capture motion context
                n_frames = img.n_frames
                frame_indices = [int(i * (n_frames - 1) / 3) for i in range(4)]
                
                for idx in frame_indices:
                    img.seek(idx)
                    # Convert to RGB (JPEGs don't support RGBA/P)
                    frame_rgb = img.convert('RGB')
                    
                    # Save to memory buffer
                    buf = io.BytesIO()
                    frame_rgb.save(buf, format='JPEG', quality=85)
                    image_data = buf.getvalue()
                    
                    parts.append({
                        "mime_type": "image/jpeg",
                        "data": image_data
                    })
        except Exception as e:
            print(f"Error processing GIF {filename}: {e}")
            return {"error": f"Image processing failed: {e}", "folder": pair_folder}

    # API Call with Retry Logic
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = model.generate_content(
                parts,
                generation_config=genai.types.GenerationConfig(
                    response_mime_type="application/json",
                    temperature=0.2
                )
            )
            
            content_text = response.text
            
            # Clean and Parse JSON
            cleaned_text = clean_json_text(content_text)
            try:
                parsed_json = json.loads(cleaned_text)
            except json.JSONDecodeError as je:
                print(f"JSON Decode Error for {pair_name}: {je}")
                print(f"Raw text was: {content_text[:200]}...")
                raise je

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

        except exceptions.ResourceExhausted as e:
             err_str = str(e)
             print(f"Rate limit hit ({pair_name})")
             
             # Check if it is a Daily limit
             if "PerDay" in err_str:
                 print("\nCRITICAL: Daily Quota Exceeded for this model!")
                 print(f"Error details: {err_str}")
                 print("Switching models or waiting 24h is required.")
                 return {"error": "Daily Quota Exceeded"}
                 
             print(f"Sleeping... ({attempt+1}/{max_retries})")
             time.sleep(10 * (attempt + 1))
             continue
        except exceptions.NotFound:
             # Fallback logic for model name? 
             # Assuming config is correct or user handles it.
             print(f"Model Not Found error for {pair_name}. Check MODEL_NAME.")
             return {"error": "Model Not Found"}
        except Exception as e:
            # print(f"API Error {pair_name}: {e}")
            if attempt == max_retries - 1:
                print(f"FAILED {pair_name} Error: {e}")
                return {"error": str(e), "folder": pair_folder}
            time.sleep(2 * (attempt + 1)) 

    return {"error": "Max retries reached"}

def main():
    parser = argparse.ArgumentParser(description='Batch LLM Annotator')
    parser.add_argument('--input_root', type=str, default='annotation_bone', help='Root dir containing generated GIFs')
    parser.add_argument('--output_dir', type=str, default='annotation_tools_final/raw_responses', help='Dir to save JSON responses')
    parser.add_argument('--workers', type=int, default=1, help='Number of parallel threads')
    parser.add_argument('--part', type=str, default=None, help='Specific body part to process (e.g. Head_Spine)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize SDK
    genai.configure(api_key=config.API_KEY)
    
    # Try creating model, fallback if needed
    model_name = config.MODEL_NAME
    try:
        model = genai.GenerativeModel(model_name)
    except Exception:
        model = genai.GenerativeModel("gemini-1.5-pro-latest") 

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

    # Process with ThreadPool
    # Adjust delay based on worker count to avoid rate limits
    # The user's quota seems to be ~5 RPM for Gemini 2.5 Flash
    # Safe bet: 15 seconds delay for single worker to stay under limit.
    delay_per_request = 15.0 if args.workers == 1 else 3.0

    print(f"Found {len(tasks)} token pairs to annotate using model: {model_name}")
    print(f"Worker threads: {args.workers}, Delay per request: {delay_per_request}s")
    
    results = []
    
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_token_pair, group, folder, args.output_dir, model, delay_per_request): (group, folder) for group, folder in tasks}
        
        for future in tqdm(futures, total=len(tasks), desc="Annotating"):
            try:
                res = future.result()
                if res:
                    results.append(res)
            except Exception as e:
                print(f"Task failed: {e}")

    print("Processing complete.")

if __name__ == "__main__":
    main()
