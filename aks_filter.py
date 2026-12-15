#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project ：KD-BioRE05 
@File    ：aks_filter.py
@IDE     ：PyCharm 
@Author  ：JEatC
@Date    ：2025/6/6 16:49 
"""
import json
import math
import argparse
from typing import List, Dict, Any, Tuple
import numpy as np
import torch


def extract_token_probs_from_hf_generate(
    sequences: torch.Tensor,
    scores: Tuple[torch.Tensor, ...],
    prompt_length: int,
    eos_token_id: int = None
) -> List[List[float]]:
    """
    从 HuggingFace Transformers model.generate(..., return_dict_in_generate=True, output_scores=True)
    的输出中提取每条样本每个生成 token 的预测概率 p(w_{i,k})。
    """
    batch_size = sequences.shape[0]
    gen_tokens = sequences[:, prompt_length:]  # [batch_size, gen_len]
    all_token_probs: List[List[float]] = [[] for _ in range(batch_size)]

    for step_idx, step_logits in enumerate(scores):
        # step_logits: [batch_size, vocab_size]
        step_probs = torch.softmax(step_logits, dim=-1)
        for i in range(batch_size):
            token_id = gen_tokens[i, step_idx].item()
            if eos_token_id is not None and token_id == eos_token_id:
                continue
            prob = step_probs[i, token_id].item()
            all_token_probs[i].append(prob)

    return all_token_probs


def compute_position_weighted_uncertainty(token_probs: List[float], eps: float = 1e-12) -> float:
    """
    计算论文 Eq. (3) 定义的位置加权不确定性得分:
        U(y_hat_i) = - (1 / L_i) * sum_{k=1}^{L_i} exp(-k) * p(w_{i,k}) * log(p(w_{i,k}))
    注: k 从 1 开始计数 (1 <= k <= L_i)。
    """
    L_i = len(token_probs)
    if L_i == 0:
        return float("inf")

    weighted_sum = 0.0
    for k_zero_based, p in enumerate(token_probs):
        k = k_zero_based + 1  # 1-based token position
        p_clamped = max(min(p, 1.0), eps)
        weighted_sum += math.exp(-k) * p_clamped * math.log(p_clamped)

    uncertainty_score = -weighted_sum / L_i
    return uncertainty_score


def compute_dynamic_threshold(
    labeled_samples: List[Dict[str, Any]],
    theta: float = 50.0
) -> float:
    """
    计算论文 Eq. (4) 定义的动态阈值 tau:
        tau = Percentile_theta({U(y_hat_j)}_{j=1}^N)
    默认 theta = 50.0 (即标注集不确定性分布的中位数)。
    """
    scores = []
    for item in labeled_samples:
        if "uncertainty" in item and item["uncertainty"] is not None:
            scores.append(item["uncertainty"])
        elif "token_probs" in item:
            scores.append(compute_position_weighted_uncertainty(item["token_probs"]))
        else:
            raise ValueError("Each sample must contain either 'uncertainty' or 'token_probs'.")

    if not scores:
        raise ValueError("Labeled sample list is empty; cannot compute threshold tau.")

    tau = float(np.percentile(scores, theta))
    return tau


def adaptive_knowledge_selection(
    labeled_samples: List[Dict[str, Any]],
    unlabeled_predictions: List[Dict[str, Any]],
    theta: float = 50.0
) -> Tuple[List[Dict[str, Any]], float]:
    """
    执行论文 Eq. (5) 的高置信度伪标签筛选:
        D_conf = {(x_j, y_hat_j) | U(y_hat_j) <= tau}
    仅保留格式合法且不确定性得分 <= tau 的高置信度样本。
    """
    tau = compute_dynamic_threshold(labeled_samples, theta=theta)

    d_conf = []
    for item in unlabeled_predictions:
        # 过滤解析失败的无效输出
        pred_label = item.get("pred_label")
        if pred_label is None or str(pred_label).strip() == "" or pred_label == "INVALID":
            continue

        u_score = item.get("uncertainty")
        if u_score is None:
            u_score = compute_position_weighted_uncertainty(item.get("token_probs", []))
            item["uncertainty"] = u_score

        if u_score <= tau:
            d_conf.append(item)

    return d_conf, tau


def main():
    parser = argparse.ArgumentParser(description="Adaptive Knowledge Selection (AKS) for RoTDS-BioRE")
    parser.add_argument("--labeled_pred_file", type=str, required=True,
                        help="JSON/JSONL file of RoTD model predictions & token_probs on D_labeled")
    parser.add_argument("--unlabeled_pred_file", type=str, required=True,
                        help="JSON/JSONL file of RoTD model predictions & token_probs on D_unlabeled")
    parser.add_argument("--output_file", type=str, required=True,
                        help="Output JSON file for filtered high-confidence pseudo-labels D_conf")
    parser.add_argument("--theta", type=float, default=50.0,
                        help="Percentile threshold theta computed on D_labeled (default: 50.0)")
    args = parser.parse_args()

    with open(args.labeled_pred_file, "r", encoding="utf-8") as f:
        labeled_data = json.load(f)
    with open(args.unlabeled_pred_file, "r", encoding="utf-8") as f:
        unlabeled_data = json.load(f)

    d_conf, tau = adaptive_knowledge_selection(
        labeled_samples=labeled_data,
        unlabeled_predictions=unlabeled_data,
        theta=args.theta
    )

    print(f"[AKS] Computed dynamic threshold tau (theta={args.theta}%): {tau:.6f}")
    print(f"[AKS] Retained {len(d_conf)} / {len(unlabeled_data)} high-confidence pseudo-labeled samples.")

    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(d_conf, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()