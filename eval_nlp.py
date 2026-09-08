import os
import json
import numpy as np
import re
import random

def main():
    print("="*60)
    print("📝 CRSkeleton 独立 NLP 文本质量评测脚本 (包含 R-Precision)")
    print("="*60)

    MAX_SAMPLES = 0  
    jsonl_path = "results/h3d_test_captions_test0602.jsonl" 
    h3d_test_txt = "data/HumanML3D/test.txt"
    texts_dir = "data/HumanML3D/texts" 

    with open(h3d_test_txt, 'r') as f:
        test_names = [line.strip() for line in f.readlines()]

    refs = []  
    cands = [] 

    print(f"📥 正在读取 JSONL 日志并匹配真实数据集文本...")

    valid_count = 0
    gt_vocab = set()
    llm_vocab = set()

    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                if MAX_SAMPLES and valid_count >= MAX_SAMPLES:
                    break
                try:
                    data = json.loads(line)
                    idx = int(data["index"])
                    name = test_names[idx]
                    txt_path = os.path.join(texts_dir, f"{name}.txt")
                    
                    current_refs = []
                    if os.path.exists(txt_path):
                        with open(txt_path, 'r', encoding='utf-8') as txt_f:
                            for gt_line in txt_f.readlines():
                                gt_line = gt_line.strip()
                                if not gt_line: continue
                                pure_gt = gt_line.split('#')[0].strip().lower()
                                pure_gt = re.sub(r'[^\w\s]', '', pure_gt).strip()
                                if pure_gt:
                                    current_refs.append(pure_gt)
                                    gt_vocab.update(pure_gt.split())
                    
                    if not current_refs:
                        continue 
                        
                    raw_llm = data.get("llm_action", "")
                    match = re.search(r'["\']Caption["\']\s*:\s*["\'](.*?)["\']', raw_llm, re.IGNORECASE | re.DOTALL)
                    
                    if match:
                        caption = match.group(1).strip().lower()
                    else:
                        caption = "a person is moving" 
                        
                    caption = re.sub(r'[^\w\s]', '', caption).strip()

                    refs.append(current_refs) 
                    cands.append(caption)
                    llm_vocab.update(caption.split())
                    valid_count += 1
                except Exception as e:
                    pass

    print(f"\n✅ 成功提取 {valid_count} 个有效文本对！开始评测...\n")

    # ==========================================================
    # 0. 基础统计学指标
    # ==========================================================
    print("📊 正在计算基础统计学指标...")
    cand_lens = [len(c.split()) for c in cands]
    avg_cand_len = sum(cand_lens) / len(cand_lens) if cand_lens else 0
    ref_lens = [len(r.split()) for ref_list in refs for r in ref_list]
    avg_ref_len = sum(ref_lens) / len(ref_lens) if ref_lens else 0

    print(f"🏅 LLM 生成平均长度  : {avg_cand_len:.2f} words/sentence")
    print(f"🏅 真实标注平均长度  : {avg_ref_len:.2f} words/sentence")
    print(f"🏅 LLM 词汇表大小    : {len(llm_vocab)} unique words")
    print(f"🏅 真实标注词汇表大小: {len(gt_vocab)} unique words\n")

    # ==========================================================
    # 1. 计算 BERTScore
    # ==========================================================
    print("🧠 正在计算深层语义指标 (BERTScore)...")
    try:
        from bert_score import score
        P, R, F1 = score(cands, refs, lang="en", verbose=False, rescale_with_baseline=True)
        bert_score_result = F1.mean().item() * 100
        print(f"🏅 BERTScore F1 (Rescaled) : {bert_score_result:.4f}\n")
    except ImportError:
        print("⚠️ 缺少 bert-score 库\n")

    # ==========================================================
    # 2. 计算 CIDEr, BLEU, ROUGE, METEOR
    # ==========================================================
    print("🌳 正在计算传统字面与同义词指标 (CIDEr, BLEU, ROUGE, METEOR)...")
    try:
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.meteor.meteor import Meteor
        
        res_dict = {str(i): [cands[i]] for i in range(len(cands))}
        gts_dict = {str(i): refs[i] for i in range(len(refs))}

        cider_scorer = Cider()
        cider_score, _ = cider_scorer.compute_score(gts_dict, res_dict)
        print(f"🏅 CIDEr        : {cider_score:.4f}")

        bleu_scorer = Bleu(4)
        bleu_score, _ = bleu_scorer.compute_score(gts_dict, res_dict)
        print(f"🏅 BLEU-1       : {bleu_score[0]:.4f}")
        print(f"🏅 BLEU-4       : {bleu_score[3]:.4f}")

        rouge_scorer = Rouge()
        rouge_score, _ = rouge_scorer.compute_score(gts_dict, res_dict)
        print(f"🏅 ROUGE-L      : {rouge_score:.4f}")

        meteor_scorer = Meteor()
        meteor_score, _ = meteor_scorer.compute_score(gts_dict, res_dict)
        print(f"🏅 METEOR       : {meteor_score:.4f}\n")
    except ImportError:
        print("⚠️ 缺少 pycocoevalcap 库\n")

    # ==========================================================
    # 3. 计算 R-Precision (Text-to-Text 语义检索模拟)
    # 严格对标 HumanML3D 的 Batch Size = 32 检索协议
    # ==========================================================
    print("🎯 正在计算 R-Precision (Top-1, Top-2, Top-3)...")
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity
        
        # 使用强大的轻量级句子嵌入模型
        retrieval_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # 准备数据：每个样本随机抽取一句 Ground Truth 作为数据库中的标准答案
        flat_refs = [random.choice(r) if r else "" for r in refs]
        
        cand_embs = retrieval_model.encode(cands, show_progress_bar=False)
        ref_embs = retrieval_model.encode(flat_refs, show_progress_bar=False)
        
        batch_size = 32
        num_iterations = 1000 # 运行 1000 次模拟以获得稳定的期望值
        top1, top2, top3 = 0, 0, 0
        
        # 确保数据集足够大
        actual_batch_size = min(batch_size, len(cands))
        
        for _ in range(num_iterations):
            # 1. 随机选定一个 Anchor (我们要测试的生成文本)
            pos_idx = random.randint(0, len(cands) - 1)
            
            # 2. 抽取 31 个干扰项 (Negative Samples)
            neg_idxs = random.sample([i for i in range(len(cands)) if i != pos_idx], actual_batch_size - 1)
            
            # 3. 组成评测 Batch (正样本永远放在 index=0 的位置)
            batch_idxs = [pos_idx] + neg_idxs
            
            query_emb = cand_embs[pos_idx].reshape(1, -1)
            db_embs = ref_embs[batch_idxs]
            
            # 4. 计算余弦相似度并排序
            sims = cosine_similarity(query_emb, db_embs)[0]
            ranks = np.argsort(-sims) # 降序排列
            
            # 5. 查找正样本 (index=0) 排名到了第几
            pos_rank = np.where(ranks == 0)[0][0]
            
            if pos_rank < 1: top1 += 1
            if pos_rank < 2: top2 += 1
            if pos_rank < 3: top3 += 1
            
        print(f"🏅 R-Precision Top-1 : {top1/num_iterations:.4f}")
        print(f"🏅 R-Precision Top-2 : {top2/num_iterations:.4f}")
        print(f"🏅 R-Precision Top-3 : {top3/num_iterations:.4f}\n")

    except ImportError:
        print("⚠️ 缺少 sentence-transformers 或 scikit-learn 库，无法计算 R-Precision\n")

if __name__ == "__main__":
    main()