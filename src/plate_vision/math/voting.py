from typing import List, Tuple
import numpy as np


def compute_median_corner_stack(valid_stacks: np.ndarray) -> np.ndarray:
    """Считает попиксельную медиану 4 углов по всем чипам: (N, 4, D, D) -> (4, D, D)."""
    n_stacks = valid_stacks.shape[0]
    mid_idx = n_stacks >> 1
    if n_stacks & 1:
        return np.partition(valid_stacks, mid_idx, axis=0)[mid_idx]
    part_st = np.partition(valid_stacks, (mid_idx - 1, mid_idx), axis=0)
    return 0.5 * (part_st[mid_idx - 1] + part_st[mid_idx])


def score_4_patches_median(stack4: np.ndarray) -> Tuple[int, float]:
    """Определяет угол, наиболее отличающийся по L1 от медианы трёх остальных, и отношение top1/top2."""
    s0, s1, s2, s3 = stack4[0], stack4[1], stack4[2], stack4[3]
    sum_all = s0 + s1 + s2 + s3
    diffs = [0.0, 0.0, 0.0, 0.0]

    for k, (a, b, c) in enumerate(((s1, s2, s3), (s0, s2, s3), (s0, s1, s3), (s0, s1, s2))):
        mn = np.minimum(np.minimum(a, b), c)
        mx = np.maximum(np.maximum(a, b), c)
        med = (sum_all - stack4[k]) - mn - mx
        diffs[k] = float(np.mean(np.abs(stack4[k] - med)))

    best_idx, best_v, second_v = 0, diffs[0], -1.0
    for k in range(1, 4):
        v = diffs[k]
        if v > best_v:
            second_v, best_v, best_idx = best_v, v, k
        elif v > second_v:
            second_v = v

    return best_idx, best_v / (second_v + 1e-5)


def vote_individual_chips(
    valid_stacks: np.ndarray,
    plate_corners: np.ndarray,
    global_key_idx: int,
) -> Tuple[List[int], List[Tuple[int, int, float]]]:
    """
    Сопоставляет каждый чип с эталоном ключа и эталоном обычного угла.
    Возвращает (chip_votes[4], список (индекс_в_valid_stacks, best_corner, score)).
    """
    chip_votes = [0, 0, 0, 0]
    per_chip_hits: List[Tuple[int, int, float]] = []
    n_stacks = valid_stacks.shape[0]
    if n_stacks == 0:
        return chip_votes, per_chip_hits

    n_pix = plate_corners.shape[1] * plate_corners.shape[2]
    other_idxs = [m for m in range(4) if m != global_key_idx]
    master_key_v = plate_corners[global_key_idx].ravel()[None, None, :]
    master_reg_v = np.mean(plate_corners[other_idxs].reshape(3, -1), axis=0)[None, None, :]

    all_chips_arr = valid_stacks.reshape(n_stacks, 4, n_pix)
    likeness = (
        np.mean(np.abs(all_chips_arr - master_reg_v), axis=2)
        - np.mean(np.abs(all_chips_arr - master_key_v), axis=2)
    )
    best_ks = np.argmax(likeness, axis=1)
    part = np.partition(likeness, -2, axis=1)
    top1, top2 = part[:, -1], part[:, -2]
    valid_mask = (top1 > 0.04) & ((top1 - top2) > 0.03)

    for idx_item in np.nonzero(valid_mask)[0]:
        bk = int(best_ks[idx_item])
        chip_votes[bk] += 1
        per_chip_hits.append((int(idx_item), bk, 1.0 + float(top1[idx_item] - top2[idx_item])))

    return chip_votes, per_chip_hits