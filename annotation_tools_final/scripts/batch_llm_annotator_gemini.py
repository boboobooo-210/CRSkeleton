#!/usr/bin/env python3
"""
Batch LLM Annotator for Gemini Models
=====================================
Uses OpenAI-Compatible API (e.g., CherryChat)

Default: gemini-3-pro-preview
Usage:
    python annotation_tools_final/scripts/batch_llm_annotator_gemini.py --api_key sk-... --model gemini-3-pro-preview
"""

import os
import sys
import glob
import json
import time
import argparse
import base64
import io
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from openai import OpenAI

# ================= CONFIGURATION =================
DEFAULT_API_KEY = os.getenv("GEMINI_API_KEY")
DEFAULT_BASE_URL = "https://llmxapi.com/v1" # Adjusted for aggregator usage
DEFAULT_MODEL = "gemini-2.5-flash" 
DEFAULT_OUTPUT_DIR = "annotation_tools_final/Gemini_responses_5p_final_final_250305"
# =================================================

def encode_image_to_base64(image_path):
    """Convert image file to pure base64 string"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def extract_frames_from_gif(gif_path):
    """Extract and combine frames from GIF into a list of base64 images"""
    frames_b64 = []
    try:
        with Image.open(gif_path) as img:
            n_frames = img.n_frames
            # Take up to 4 key frames
            indices = [int(i * (n_frames - 1) / 3) for i in range(4)]
            
            for idx in indices:
                img.seek(idx)
                frame_rgb = img.convert('RGB')
                
                # Reverted: No resizing/thumbnail for Gemini 2.5 Flash
                # frame_rgb.thumbnail((512, 512))
                
                buf = io.BytesIO()
                # Reverted: Quality back to 85 for better detail
                frame_rgb.save(buf, format='JPEG', quality=85) 
                frames_b64.append(base64.b64encode(buf.getvalue()).decode('utf-8'))
    except Exception as e:
        print(f"Error reading GIF {gif_path}: {e}")
    return frames_b64

import re

def clean_json_text(text):
    # 1. Try to find markdown JSON block (robust regex)
    pattern = r"```(?:json)?\s*(\{.*?\})\s*```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1)

    # 2. Naive Markdown cleaning if regex fails (e.g. missing closing fence)
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:].strip()
    elif text.startswith("```"):
        text = text[3:].strip()
    if text.endswith("```"):
        text = text[:-3].strip()

    # 3. Find outer braces as final fallback
    start = text.find('{')
    end = text.rfind('}')
    
    # If both exist, take the inner content
    if start != -1 and end != -1 and end > start:
        return text[start:end+1]
    
    # If only start exists (truncated), return from start so we get a better JSON error
    if start != -1:
        return text[start:]
        
    return text

def process_token_pair(client, group_name, pair_folder, output_dir, model_name):
    pair_name = os.path.basename(pair_folder)
    result_file = os.path.join(output_dir, f"{group_name}__{pair_name}.json")
    
    # Resume Logic: Skip if file already exists and is not empty
    if os.path.exists(result_file):
        try:
            with open(result_file, 'r') as f:
                data = json.load(f)
                if "annotation" in data and data["annotation"]:
                    # print(f"Skipping {pair_name} (Already done)")
                    return None
        except:
            pass # If file is corrupted, re-run it

    # Get sample (Reduce to 1 sample to save cost/tokens, 4 frames per sample)
    gif_files = sorted(glob.glob(os.path.join(pair_folder, "*.gif")))[:1]
    if not gif_files:
        return {"error": "No GIFs", "folder": pair_folder}

    # Construct Messages - Dynamic Prompting based on Anatomy
    clean_group_name = group_name.replace("_", " ")
    gn_lower = clean_group_name.lower()

    # 1. Base System Persona & Global Rules (DETAILED MODE)
    base_system = f"""You are a Senior Anatomist specializing in Human Movement Analysis. 
Task: detailed biomechanical analysis of the **RED HIGHLIGHTED PART** ({clean_group_name}) in a static 360-degree view.

**GOAL: VISUALIZABLE DESCRIPTION**
Your description must be precise enough that a blindfolded person could reconstruct the pose 70% accurately just by listening to your text.

**CRITICAL: SPATIAL INTERACTION & ANATOMY**
1. **Geometric Specificity (Standard Reference)**: 
   - **USE APPROXIMATE ANGLES**: Compare joints to standard checkpoints: **~30°, ~60°, ~90°, ~120°, ~150°, ~180° (Straight)**.
   - Use Anatomical Planes (Sagittal, Frontal, Transverse) to describe direction.
2. **Terminal Point Localization**: 
   - **Reference Frame**: Describe location relative to **TRUNK Landmarks** (Head, Neck, Chest, Stomach, Waist, Hip).
   - **No Ground Dependency**: Do NOT assume a floor exists. Use "lowest point of the body" or "distal to hip" instead of "on the ground".
3. **Local Geometry Only**: 
   - DO NOT infer the person's global posture (like squatting, running, sitting). Just describe the geometric arrangement of the highlighted limb itself.

**REQUIREMENTS:**
1. **Interactive Zones**: Explicitly mention if the part interacts with: **Head, Neck, Chest, Stomach, Waist, Hip**. 
2. **Rich Anatomical Report**: (**40-100 words**)
   - Start with the proximal joint (Shoulder/Hip), then distal (Elbow/Knee), then terminal (Wrist/Foot).
3. **Strict Objectivity**: Use standard terms (Flexion, Abduction) + Geometric Angles.
4. **Target Focus**: Only describe the **{clean_group_name}**.
"""

    # 2. Part-Specific Instructions (DETAILED)
    specific_instructions = ""
    example_output = ""
    
    # Bug Fix: Ensure 'lower limb' doesn't match 'limb' in upper category
    is_lower = any(k in gn_lower for k in ['leg', 'foot', 'hip', 'knee', 'ankle', 'thigh', 'toe', 'lower'])
    is_upper = any(k in gn_lower for k in ['hand', 'wrist', 'finger', 'thumb', 'arm', 'elbow', 'shoulder', 'upper'])
    
    if is_upper and not is_lower:
        # Upper Limb Logic - Focus on Hand Location & Interaction Zones
        specific_instructions = f"""TARGET: {clean_group_name}
Please provide a detailed report on:

1. **Hand Location (Use WRIST as Proxy)**: 
   - **Crucial Rule**: The input visual (skeleton) treats the **WRIST joint** as the **HAND** location.
   - **Output Requirement**: In your description, ALWAYS use the term "**The Hand**" to describe the Wrist's location.
   - **Do NOT** mention "wrist joint" or "fingers not visible". Just say "The Hand is located at..."
   - **Zones**: Locate Hand relative to: Head, Face, Neck, Chest, Stomach, Waist, or Hip.

2. **Joint Geometry**:
   - **Shoulder**: Flexion/Abduction angle.
   - **Elbow Angle**: Compare to Reference Angles (**30°, 60°, 90°, 120°, 150°, 180°**).
   - **Forearm**: Describes the approach vector of the hand.

3. **Zone Classification (Must Select One)**:
   - **[Zone: Head/Face]**: Hand near head/face/ear.
   - **[Zone: Neck/Shoulder]**: Hand near neck or opposite shoulder.
   - **[Zone: Chest]**: Hand in front of upper torso.
   - **[Zone: Belly/Waist]**: Hand near stomach or waistline.
   - **[Zone: Side/Neutral]**: Hand hanging vertically.

4. **Negative Constraint**: 
   - DO NOT say "Person is standing". Describe the arm's geometry relative to the trunk.
"""
        example_output = 'Example: "The shoulder is abducted ~45 degrees in the Frontal Plane. The ELBOW is flexed to approximately **60 degrees**. [Zone: Chest] **The Hand** is positioned medially in front of the Chest, with the forearm prone. The hand appears to be interacting with the upper torso."'

    elif is_lower:
        # Lower Limb Logic - Focus on Geometry and Relative Position (No Posture Inference!)
        specific_instructions = f"""TARGET: {clean_group_name}
Please provide a detailed report on:

1. **Foot Location (Use ANKLE/FOOT as Proxy)**: 
   - **Crucial Rule**: Describe where the foot is located relative to the **Hip/Pelvis**.
   - **Zones**: Locate Foot relative to the body's midline and base: Keep it simple (e.g., directly below hip, anterior/forward of hip, lateral to hip, posterior to hip).
   - **Constraint**: **DO NOT use "Ground" or "Floor"**. Use "Lowest point" or "distal end".

2. **Joint Geometry**:
   - **Hip Angle**: Flexion/Abduction relative to Trunk.
   - **Knee Angle Check**: Compare to Reference Angles (**30°, 60°, 90°, 120°, 150°, 180°**). Describe if it's straight, slightly bent, or deeply flexed.

3. **Zone Classification (Must Select One)**:
   - **[Zone: Neutral/Below]**: Foot is directly below the hip, knee is mostly straight (~150°-180°).
   - **[Zone: Forward/Elevated]**: Foot is positioned anteriorly (forward), hip is flexed.
   - **[Zone: Lateral/Abducted]**: Foot is positioned out to the side (lateral), hip is abducted.
   - **[Zone: Posterior/Flexed]**: Foot is positioned behind the body, knee is bent backward.

4. **Negative Constraint**:
   - **CRITICAL**: DO NOT infer global posture! DO NOT say "Squat", "Standing", "Sitting", or "Lying down". 
   - You only see ONE leg. Just describe its local geometry accurately in a fluent text (**40-80 words**).
"""
        example_output = 'Example: "The hip is flexed to approximately 60 degrees, bringing the thigh forward. The knee is bent to ~120 degrees. [Zone: Forward/Elevated] The foot is positioned anterior to the pelvic axis, demonstrating a clear forward and elevated geometry for this specific limb."'

    elif any(k in gn_lower for k in ['head', 'neck', 'spine', 'trunk', 'torso']):

        # Head/Spine Logic
        specific_instructions = f"""TARGET: {clean_group_name}
Please provide a detailed report on:
1. **Cervical Spine**: Head tilt/rotation?
2. **Thoracic/Lumbar**: Kyphosis/Lordosis status?
3. **Trunk Rotation**: Alignment of shoulders vs pelvis.
"""
        example_output = 'Example: "The cervical spine is neutral. The thoracic and lumbar segments are extended, reducing natural kyphosis. No trunk rotation is observed in the transverse plane, maintaining shoulder-pelvis alignment."'

    else:
        # Default / Upper Limb Logic
        specific_instructions = f"""TARGET: {clean_group_name}
Please provide a detailed report on:
1. **Joint Angles**: Describe the Elbow and Shoulder state in detail.
   - **Check for Layout**: Is the arm fully straight? If so, emphasize "Full Extension".
2. **Spatial Orientation**: Where is the limb pointing? (e.g., Forward, Up, Outwards).
3. **Side Check**: Ensure you describe the **{clean_group_name}**, not the opposite side.
"""
        example_output = 'Example: "The shoulder is abducted 90 degrees in the frontal plane and internally rotated. The elbow is fully extended, directing the forearm laterally away from the trunk."'

    # 3. Final Content Assembly
    final_system_prompt = f"""{base_system}

{specific_instructions}

**OUTPUT FORMAT (JSON Only)**:
{{
  "consistency": "High" | "Partial" | "Low",
  "outliers": [],
  "description": "{example_output}",
  "short_label": "3-7 word ACTION-ORIENTED summary. Use verb phrases indicating direction/movement (e.g., 'Leaning left', 'Reaching upward', 'Leg crossing forward') instead of static terms like 'Extended' whenever possible."
}}
"""

    messages = [
        {
            "role": "system",
            "content": final_system_prompt
        }
    ]

    user_prompt_text = f"""Target Structure: **{clean_group_name}** (Highlighted in RED).
    
    Analyze the static pose of this {clean_group_name} based on the anatomical rules provided.
    """

    user_content = [{"type": "text", "text": user_prompt_text}]
    
    # Add image frames
    for gif in gif_files:
        frames = extract_frames_from_gif(gif)
        for f_b64 in frames:
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{f_b64}"}
            })
            
    messages.append({"role": "user", "content": user_content})

    # Retry Logic
    max_retries = 10  # Reduced from 10 to 3 to save quota
    
    # Exponential Backoff with Jitter
    # Wait: 2s, 4s, 8s...
    
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.2,
                top_p=0.8,
                max_tokens=4096,  # Increased to prevent JSON truncation
                timeout=30 # Add timeout to prevent hanging forever
            )
            
            content = completion.choices[0].message.content
            if not content:
                raise ValueError("Empty response content (Possible Safety Filter triggered)")
            
            cleaned_json = clean_json_text(content)
            if not cleaned_json:
                raise ValueError(f"No JSON found in response. Raw: {content[:100]}...")
                
            try:
                parsed = json.loads(cleaned_json)
            except json.JSONDecodeError as jde:
                # Debug bad response
                print(f"\n[DEBUG] JSON Parse Failed for {pair_name}.")
                print(f"Exception: {jde}")
                print(f"Raw Snippet:100: {content[:100]}...")
                print(f"Cleaned Snippet:100: {cleaned_json[:100]}...")
                raise

            final_output = {
                "group": group_name,
                "pair_id": pair_name,
                "samples": [os.path.basename(g) for g in gif_files],
                "annotation": parsed
            }

            with open(result_file, 'w') as f:
                json.dump(final_output, f, indent=2)
            
            print(f"Saved: {result_file}")
            return final_output

        except Exception as e:
            print(f"❌ Error evaluating {pair_name}: {e}. Retrying ({attempt+1}/{max_retries})...")
            # Increase wait time: 2s -> 5s -> 10s base wait
            wait_time = 5 * (attempt + 1)
            time.sleep(wait_time)
            
            if attempt == max_retries - 1:
                # Even after 10 tries, if it fails, we log it but don't crash
                return {"error": str(e)}

    return {"error": "Failed"}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4, help="Decrease workers if seeing 503/Empty errors")
    parser.add_argument('--input_dir', type=str, default="annotation_bone_update_5p_final", help="Input directory containing specialized part folders")
    parser.add_argument('--part', type=str, default=None)
    parser.add_argument('--api_key', type=str, default=DEFAULT_API_KEY, help="API Key")
    parser.add_argument('--base_url', type=str, default=DEFAULT_BASE_URL, help="API Base URL")
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL, help="Model Name")
    args = parser.parse_args()

    if not args.api_key:
        print("❌ Error: API Key required.")
        sys.exit(1)

    client = OpenAI(
        api_key=args.api_key,
        base_url=args.base_url,
    )

    # Task Discovery
    tasks = []
    if args.part:
        root = os.path.join(args.input_dir, args.part)
        group_dirs = [root] if os.path.isdir(root) else []
    else:
        group_dirs = glob.glob(os.path.join(args.input_dir, "*"))

    for g_dir in group_dirs:
        g_name = os.path.basename(g_dir)
        # Support both 'Pair_' (Legacy) and 'Tokens_' (New) naming conventions
        subfolders = glob.glob(os.path.join(g_dir, "Pair_*")) + glob.glob(os.path.join(g_dir, "Tokens_*"))
        for pair in subfolders:
            tasks.append((g_name, pair))

    print(f"Annotating {len(tasks)} pairs with {args.model} into {DEFAULT_OUTPUT_DIR}...")
    
    # Ensure output directory exists [CRITICAL FIX]
    os.makedirs(DEFAULT_OUTPUT_DIR, exist_ok=True)
    
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = []
        for group, folder in tasks:
            # time.sleep(0.01) # Small scheduling gap
            futures.append(executor.submit(
                process_token_pair, client, group, folder, DEFAULT_OUTPUT_DIR, args.model
            ))
        
        for _ in tqdm(as_completed(futures), total=len(tasks)):
            try:
                _.result()
            except Exception as e:
                print(e)

if __name__ == "__main__":
    main()
