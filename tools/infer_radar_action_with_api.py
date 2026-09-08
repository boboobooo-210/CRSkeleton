#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Radar flow: radar feature map -> skeleton extraction -> codebook tokens -> LLM inference.
Outputs JSONL with token sequence and LLM response.
"""

import os
import json
import argparse
import numpy as np
from tqdm import tqdm

from openai import OpenAI

# Project imports
from tools.skeleton_extraction_reconstruction_pipeline import (
    SkeletonExtractionReconstructionPipeline,
    load_test_radar_data,
)
from llm_tools.infer_action_with_api import (
    load_token_dict,
    infer_sequence_with_llm,
    DEFAULT_API_KEY,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--extractor_model', default='mars_transformer_best.pth')
    parser.add_argument('--gcn_model', default='experiments/gcn_skeleton_context_aware_5p/NTU_models/gcn_skeleton_context_aware_5p_best_bone_update_final/ckpt-best.pth')
    parser.add_argument('--gcn_config', default='cfgs/NTU_models/gcn_skeleton_context_aware_5p.yaml')
    parser.add_argument('--radar_data', default='/home/uo/myProject/HumanPoint-BERT/data/MARS/featuremap_test.npy')
    parser.add_argument('--num_samples', type=int, default=20)
    parser.add_argument('--token_dict', default='llm_tools/token_dictionary.json')
    parser.add_argument('--output_file', default='llm_tools/inference_results_radar.jsonl')
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--max_tokens', type=int, default=2048)
    parser.add_argument('--base_url', default=DEFAULT_BASE_URL)
    parser.add_argument('--api_key', default=DEFAULT_API_KEY)
    parser.add_argument('--retry', type=int, default=3)
    parser.add_argument('--sleep', type=float, default=0.2)
    args = parser.parse_args()

    if not args.api_key:
        raise RuntimeError('Missing API key. Please set GEMINI_API_KEY or pass --api_key.')

    # Init pipeline
    pipeline = SkeletonExtractionReconstructionPipeline(
        args.extractor_model,
        args.gcn_model,
        args.gcn_config,
    )

    # Load token dictionary
    lookup, group_order = load_token_dict(args.token_dict)

    # Load radar data
    radar_data = load_test_radar_data(args.radar_data, num_samples=args.num_samples)

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)

    with open(args.output_file, 'w', encoding='utf-8') as f_out:
        for i, radar_sample in enumerate(tqdm(radar_data, desc='Radar LLM Inference')):
            result = pipeline.process_complete_pipeline(radar_sample)
            recon = result.get('reconstruction_result')
            if recon is None:
                continue

            token_sequence = recon.get('token_sequence')
            if token_sequence is None:
                continue

            # token_sequence expected shape (B, 5) or (5,)
            if isinstance(token_sequence, np.ndarray):
                tokens = token_sequence
            else:
                tokens = np.array(token_sequence)

            if tokens.ndim > 1:
                tokens = tokens[0]

            response = infer_sequence_with_llm(
                tokens=tokens,
                lookup=lookup,
                group_order=group_order,
                client=client,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                retry=args.retry,
                sleep=args.sleep,
            )

            entry = {
                'index': i,
                'tokens': tokens.tolist(),
                'response': response,
            }
            f_out.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print(f'Saved to {args.output_file}')


if __name__ == '__main__':
    main()
