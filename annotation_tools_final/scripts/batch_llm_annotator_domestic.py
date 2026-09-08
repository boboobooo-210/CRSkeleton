#!/usr/bin/env python3
"""
Batch LLM Annotator for Domestic Models (Qwen/GLM/etc.)
=======================================================
Compatible with OpenAI-format APIs (DashScope, BigModel, etc.)

Default: Alibaba Qwen-VL-Max (通义千问)
Usage:
    export DASHSCOPE_API_KEY="sk-..."
    python annotation_tools_final/scripts/batch_llm_annotator_domestic.py --workers 4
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
# 你可以在这里修改默认配置，或者通过环境变量设置
# 阿里 DashScope (推荐): https://dashscope.console.aliyun.com/
DEFAULT_API_KEY = os.getenv("DASHSCOPE_API_KEY", "YOUR_API_KEY_HERE")
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-vl-max" 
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
                buf = io.BytesIO()
                frame_rgb.save(buf, format='JPEG', quality=85)
                frames_b64.append(base64.b64encode(buf.getvalue()).decode('utf-8'))
    except Exception as e:
        print(f"Error reading GIF {gif_path}: {e}")
    return frames_b64

def clean_json_text(text):
    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end != -1:
        return text[start:end+1]
    return text.strip()

def process_token_pair(client, group_name, pair_folder, output_dir, model_name):
    pair_name = os.path.basename(pair_folder)
    result_file = os.path.join(output_dir, f"{group_name}__{pair_name}.json")
    
    # Force overwrite to ensure new prompts are applied
    # if os.path.exists(result_file):
    #     return None

    # Get sample (Reduce to 1 sample to save cost/tokens, 4 frames per sample)
    gif_files = sorted(glob.glob(os.path.join(pair_folder, "*.gif")))[:1]
    if not gif_files:
        return {"error": "No GIFs", "folder": pair_folder}

    # Construct Messages - Dynamic Prompting based on Anatomy
    clean_group_name = group_name.replace("_", " ")
    gn_lower = clean_group_name.lower()

    # 1. Base System Persona & Global Rules
    base_system = """You are a Senior Anatomist and Biomechanics Expert.
Your task is to analyze a **SINGLE STATIC 3D SKELETON POSE** viewed from a 360-degree rotating camera.
Your detailed analysis must focus on the **RED HIGHLIGHTED PART** ({clean_group_name}).

**GLOBAL RULES:**
1. **Absolute Objectivity**: Describe actual bone positions. Do NOT guess intent (e.g., "ready to run").
2. **Professional Terminology**: Use precise terms: Anterior/Posterior, Distal/Proximal, Flexion/Extension, Abduction/Adduction, Pronation/Supination.
3. **Angle Precision (NO HALLUCINATIONS)**: 
   - NEVER invent specific degree numbers unless visually obvious.
   - Use qualitative comparisons: "Fully extended (near 180 deg)", "90-degree angle", "Acute angle (<60 deg)".
   - If unsure, say "Flexed" or "Bent" without a number.
4. **Reference Frames**: referencing ground vertical, trunk midline, or adjacent bones.
5. **Anatomical Side**: Verify Left vs Right based on the target name "{clean_group_name}".
"""

    # 2. Part-Specific Instructions
    specific_instructions = ""
    example_output = ""
    
    # Common Logic: Perspective Correction
    perspective_logic = """
**VISUAL REASONING STRATEGY (CRITICAL):**
1. You are provided with 4 views (images) of the SAME static pose combined into a sequence.
2. **FORESHORTENING TRAP**: A straight limb pointing at the camera looks short/bent. 
3. **RULE**: Check ALL 4 images. If the limb appears LONG and STRAIGHT in **ANY** single view, then the limb IS extended. Ignore the views where it looks short.
"""

    if any(k in gn_lower for k in ['hand', 'wrist', 'finger', 'thumb']):
        # Hand/Wrist Logic
        specific_instructions = f"""{perspective_logic}
**TARGET: {clean_group_name}**
Please analyze:
1. **Wrist (Radiocarpal) State**:
   - Flexion (Palmar) vs Extension (Dorsal)? Degree (Slight/Mod/Extreme)?
   - Deviation: Ulnar (to pinky) or Radial (to thumb)?
2. **Forearm Rotation**:
   - Palm facing Down (Pronation), Up (Supination), or Mid-position?
3. **Fingers**:
   - Thumb: Abducted? Opposed? Adducted?
   - Fingers: Extended (open) or Flexed (fist)? Interphalangeal joints bent?
"""
        example_output = 'Example Description: "Right wrist in slight extension. Palm faces forward (Supination). Thumb abducted."'

    elif any(k in gn_lower for k in ['leg', 'foot', 'hip', 'knee', 'ankle', 'thigh']):
        # Lower Limb Logic
        specific_instructions = f"""{perspective_logic}
**TARGET: {clean_group_name}**
Please analyze:
1. **Hip**: Flexion/Extension? Abduction?
2. **Knee**: 
   - Check the PROFILE view (side view). 
   - If femur and tibia form a straight line, it is FULLY EXTENDED.
   - ONLY say "90 degrees" if it forms a perfect L-shape.
   - If unsure, stick to "Extended".
3. **Alignment**:
   - Valgus vs Varus?
"""
        example_output = 'Example Description: "Left hip in 90-deg flexion. Knee is fully extended (straight)."'

    elif any(k in gn_lower for k in ['head', 'neck', 'spine', 'trunk', 'torso']):
        # Head/Spine Logic
        specific_instructions = f"""{perspective_logic}
**TARGET: {clean_group_name}**
Please analyze:
1. **Head**: Neutral or Tilted?
2. **Spine**: Curvature?
3. **Torso**: Rotation?
"""
        example_output = 'Example Description: "Cervical spine flexed. Thoracic kyphosis excessive. Trunk rotated left."'

    else:
        # Default / Upper Limb Logic
        specific_instructions = f"""{perspective_logic}
**TARGET: {clean_group_name}**
**CRITICAL: ANATOMICAL SIDE CHECK**
- The target is **{clean_group_name}**.
- "Left" means the **Subject's Left** (Your Right if facing you).
- "Right" means the **Subject's Right** (Your Left if facing you).
- **IGNORE THE OPPOSITE LIMB**: If the target is Left, ignore the Right arm. Do not describe the wrong arm just because it is more bent/visible.
- **LOOK FOR RED**: Only describe the **RED** strokes.

**STRICT ANGLE VALIDATION:**
1. **DEFAULT TO STRAIGHT**: If the limb looks vaguely straight, label it "Fully Extended".
2. **BAN ON "90 DEGREES"**: You are FORBIDDEN from using the specific number "90 degrees" or "90°".
   - If it is a sharp right angle, say "Right angle (L-shape)".
   - If it is bent, say "Flexed" or "Bent".
   - If it is open/obtuse, say "Slight flexion".
3. **Perspective Reality**: If the arm looks like a straight line in ANY of the 4 views, it is STRAIGHT.

- Describe Flexion/Extension.
- Describe Abduction/Adduction.
"""
        example_output = 'Example Description: "Left elbow is fully extended. Shoulder is abducted approx 45 degrees. Hand is strictly aligned with forearm."'

    # 3. Final Content Assembly
    final_system_prompt = f"""{base_system}

{specific_instructions}

**OUTPUT FORMAT (JSON Only)**:
{{
  "consistency": "High" | "Partial" | "Low",
  "outliers": [],
  "description": "{example_output}",
  "short_label": "3-5 word technical summary"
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
    max_retries = 3
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.2,
                top_p=0.8,
                max_tokens=1024
            )
            
            content = completion.choices[0].message.content
            cleaned_json = clean_json_text(content)
            parsed = json.loads(cleaned_json)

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
            # print(f"Error {pair_name}: {e}")
            time.sleep(2 * (attempt + 1))
            if attempt == max_retries - 1:
                return {"error": str(e)}

    return {"error": "Failed"}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--part', type=str, default=None)
    parser.add_argument('--api_key', type=str, default=DEFAULT_API_KEY, help="API Key")
    parser.add_argument('--base_url', type=str, default=DEFAULT_BASE_URL, help="API Base URL")
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL, help="Model Name")
    args = parser.parse_args()

    # Setup Client
    if "YOUR_API_KEY" in args.api_key:
        print("❌ Error: You must provide an API Key.")
        print("1. Get key from: https://dashscope.console.aliyun.com/")
        print("2. Run: python ... --api_key sk-xxx")
        sys.exit(1)

    client = OpenAI(
        api_key=args.api_key,
        base_url=args.base_url,
    )

    # Task Discovery
    tasks = []
    if args.part:
        root = os.path.join('annotation_bone', args.part)
        group_dirs = [root] if os.path.isdir(root) else []
    else:
        group_dirs = glob.glob(os.path.join('annotation_bone', "*"))

    for g_dir in group_dirs:
        g_name = os.path.basename(g_dir)
        for pair in glob.glob(os.path.join(g_dir, "Pair_*")):
            tasks.append((g_name, pair))

    print(f"Annotating {len(tasks)} pairs with {args.model}...")
    
    # Run
    # Qwen-VL has decent rate limits (e.g. 2 calls/sec for free trial? Check console)
    # Using small delay just in case
    delay = 0.5 
    
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = []
        for group, folder in tasks:
            time.sleep(0.05) # Small scheduling gap
            futures.append(executor.submit(
                process_token_pair, client, group, folder, 'annotation_tools_final/raw_responses', args.model
            ))
        
        for _ in tqdm(futures, total=len(tasks)):
            try:
                _.result()
            except Exception as e:
                print(e)

if __name__ == "__main__":
    main()
