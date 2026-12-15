import json
import random
import argparse
from collections import defaultdict
from typing import List, Dict, Any


def label_distribution_calibration(
    samples: List[Dict[str, Any]],
    label_key: str = "pred_label",
    lam: float = 0.5,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """
    实现论文 Section 2.5 的标签分布校准 (Label Distribution Calibration, LDC):
        n'_c = round(m + lambda * (n_c - m))
    其中:
        - n_c: 类别 c 在高置信度伪标签集 D_conf 中的原始样本数
        - m:   所有出现类别的平均样本数
        - lambda in [0, 1]: 分布平滑系数 (默认 0.5；lambda=0 为完全均匀分布，lambda=1 保持原始分布)
    对 n'_c < n_c 的多数类执行无放回欠采样，对 n'_c > n_c 的少数类执行有放回过采样。
    """
    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"lambda must be in [0, 1], got {lam}")
    if not samples:
        return []

    rng = random.Random(seed)

    # 按关系类别分组
    class_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in samples:
        lbl = item[label_key]
        class_groups[lbl].append(item)

    num_classes = len(class_groups)
    total_samples = len(samples)
    mean_count = total_samples / num_classes  # m

    calibrated_samples: List[Dict[str, Any]] = []
    print(f"[LDC] Total input samples: {total_samples}, Active classes: {num_classes}, Mean count m: {mean_count:.2f}, lambda: {lam}")

    for cls_name, cls_items in sorted(class_groups.items()):
        n_c = len(cls_items)
        target_count = max(1, int(round(mean_count + lam * (n_c - mean_count))))

        if target_count < n_c:
            # 多数类欠采样 (Undersampling without replacement)
            sampled = rng.sample(cls_items, target_count)
        elif target_count > n_c:
            # 少数类过采样 (保留全部原始样本 + 有放回补充剩余样本)
            extra = rng.choices(cls_items, k=target_count - n_c)
            sampled = list(cls_items) + extra
        else:
            sampled = list(cls_items)

        print(f"  - Class '{cls_name}': original={n_c} -> calibrated={len(sampled)}")
        calibrated_samples.extend(sampled)

    rng.shuffle(calibrated_samples)
    return calibrated_samples


def main():
    parser = argparse.ArgumentParser(description="Label Distribution Calibration (LDC) for RoTDS-BioRE")
    parser.add_argument("--input_file", type=str, required=True,
                        help="Input JSON file of high-confidence pseudo-labels D_conf from AKS")
    parser.add_argument("--output_file", type=str, required=True,
                        help="Output JSON file for calibrated pseudo-labeled dataset D_pseudo")
    parser.add_argument("--label_key", type=str, default="pred_label",
                        help="Dictionary key storing the predicted relation label (default: 'pred_label')")
    parser.add_argument("--lam", type=float, default=0.5,
                        help="Calibration hyperparameter lambda in [0, 1] (default: 0.5)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducible resampling (default: 42)")
    args = parser.parse_args()

    with open(args.input_file, "r", encoding="utf-8") as f:
        d_conf = json.load(f)

    d_pseudo = label_distribution_calibration(
        samples=d_conf,
        label_key=args.label_key,
        lam=args.lam,
        seed=args.seed
    )

    print(f"[LDC] Final calibrated pseudo-labeled dataset size: {len(d_pseudo)}")

    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(d_pseudo, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()