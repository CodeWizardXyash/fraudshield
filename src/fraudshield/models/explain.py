"""Exact local SHAP explanations for FraudShield models (zero external SHAP dependency).

Supports:
- ``HistGradientBoostingClassifier`` via exact TreeSHAP (Lundberg et al., 2020, Alg. 2)
- ``LGBMClassifier`` via LightGBM's native C++ ``pred_contrib=True`` TreeSHAP
- ``CalibratedClassifierCV`` wrapping any of the above (explains the base log-odds margin)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def _unwrap_estimator(model: Any) -> Any:
    """Return the underlying base estimator if wrapped in CalibratedClassifierCV."""
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        return model.calibrated_classifiers_[0].estimator
    return model


def _in_cat_bitset(bitset: np.ndarray, val: float) -> bool:
    """Check whether integer-encoded category `val` is in a 256-bit (8 x uint32) bitset."""
    code = int(val)
    if code < 0 or code >= 256:
        return False
    return bool((int(bitset[code >> 5]) >> (code & 31)) & 1)


def _tree_shap_single_tree(
    nodes: np.ndarray,
    cat_bitsets: np.ndarray,
    x: np.ndarray,
    phi: np.ndarray,
) -> float:
    """Exact TreeSHAP (Algorithm 2) for one HistGradientBoosting TreePredictor.

    Returns the tree's expected value (base contribution) and accumulates feature
    SHAP contributions into ``phi`` in-place.
    """

    def extend(path: list[tuple[int, float, float, float]], pz: float, po: float, pi: int) -> list:
        out = [list(item) for item in path]
        depth = len(out)
        out.append([pi, pz, po, 1.0 if depth == 0 else 0.0])
        for i in range(depth - 1, -1, -1):
            out[i + 1][3] += po * out[i][3] * (i + 1) / (depth + 1)
            out[i][3] = pz * out[i][3] * (depth - i) / (depth + 1)
        return [tuple(item) for item in out]

    def unwind(path: list[tuple[int, float, float, float]], idx: int) -> list:
        out = [list(item) for item in path]
        depth = len(out) - 1
        n = out[depth][3]
        pz, po = out[idx][1], out[idx][2]
        for i in range(depth - 1, -1, -1):
            if po != 0:
                t = out[i][3]
                out[i][3] = n * (depth + 1) / ((i + 1) * po)
                n = t - out[i][3] * pz * (depth - i) / (depth + 1)
            else:
                out[i][3] = (out[i][3] * (depth + 1)) / (pz * (depth - i))
        for i in range(idx, depth):
            out[i][0], out[i][1], out[i][2] = out[i + 1][0], out[i + 1][1], out[i + 1][2]
        out.pop()
        return [tuple(item) for item in out]

    def unwound_sum(path: list[tuple[int, float, float, float]], idx: int) -> float:
        total = 0.0
        pz, po = path[idx][1], path[idx][2]
        depth = len(path) - 1
        n = path[depth][3]
        for i in range(depth - 1, -1, -1):
            if po != 0:
                tmp = n * (depth + 1) / ((i + 1) * po)
                n = path[i][3] - tmp * pz * (depth - i) / (depth + 1)
                total += tmp
            else:
                total += (path[i][3] * (depth + 1)) / (pz * (depth - i))
        return total

    def recurse(node_idx: int, path: list, pz: float, po: float, pi: int) -> float:
        path = extend(path, pz, po, pi)
        node = nodes[node_idx]
        if node["is_leaf"]:
            val = float(node["value"])
            w_sum = sum(item[3] for item in path)
            for i in range(1, len(path)):
                f_idx = path[i][0]
                phi[f_idx] += unwound_sum(path, i) * (path[i][2] - path[i][1]) * val
            return w_sum * val

        feat = int(node["feature_idx"])
        x_val = float(x[feat])
        left_idx = int(node["left"])
        right_idx = int(node["right"])

        if math.isnan(x_val):
            hot = left_idx if node["missing_go_to_left"] else right_idx
        elif node["is_categorical"]:
            bitset = cat_bitsets[int(node["bitset_idx"])]
            hot = left_idx if _in_cat_bitset(bitset, x_val) else right_idx
        else:
            hot = left_idx if x_val <= float(node["num_threshold"]) else right_idx
        cold = right_idx if hot == left_idx else left_idx

        total_count = float(node["count"])
        hot_zero = float(nodes[hot]["count"]) / total_count
        cold_zero = float(nodes[cold]["count"]) / total_count

        incoming_zero = 1.0
        incoming_one = 1.0
        existing_idx = next((i for i, item in enumerate(path) if item[0] == feat), -1)
        if existing_idx >= 0:
            incoming_zero = path[existing_idx][1]
            incoming_one = path[existing_idx][2]
            path = unwind(path, existing_idx)

        recurse(hot, path, hot_zero * incoming_zero, incoming_one, feat)
        recurse(cold, path, cold_zero * incoming_zero, 0.0, feat)
        return 0.0

    # Expected value of the tree under the training node counts.
    def expected(node_idx: int) -> float:
        node = nodes[node_idx]
        if node["is_leaf"]:
            return float(node["value"])
        total = float(node["count"])
        left_w = float(nodes[int(node["left"])]["count"]) / total
        right_w = float(nodes[int(node["right"])]["count"]) / total
        return left_w * expected(int(node["left"])) + right_w * expected(int(node["right"]))

    recurse(0, [], 1.0, 1.0, -1)
    return expected(0)


def compute_shap(
    model: Any,
    row: pd.DataFrame,
    feature_names: list[str],
    reference: dict[str, float] | None = None,
) -> tuple[float, dict[str, float], str]:
    """Compute exact SHAP values (in log-odds margin) for a single-row DataFrame.

    Returns ``(base_value, {feature_name: shap_value}, method_name)``.
    """
    base_est = _unwrap_estimator(model)
    x_arr = row[feature_names].to_numpy(dtype=float)[0]

    # 1. LightGBM native TreeSHAP
    if hasattr(base_est, "booster_"):
        contrib = np.asarray(base_est.booster_.predict(row[feature_names], pred_contrib=True))[0]
        base_value = float(contrib[-1])
        shap_map = dict(zip(feature_names, map(float, contrib[:-1]), strict=True))
        return base_value, shap_map, "tree_shap_lgbm"

    # 2. scikit-learn HistGradientBoostingClassifier exact TreeSHAP
    if hasattr(base_est, "_predictors") and hasattr(base_est, "_baseline_prediction"):
        if getattr(base_est, "_preprocessor", None) is not None and getattr(
            base_est, "is_categorical_", None
        ) is not None:
            is_cat = np.asarray(base_est.is_categorical_, dtype=bool)
            internal_names = [f for f, c in zip(feature_names, is_cat, strict=True) if c] + [
                f for f, c in zip(feature_names, is_cat, strict=True) if not c
            ]
            transformed = base_est._preprocessor.transform(row[feature_names])
            x_internal = np.asarray(transformed, dtype=float)[0]
        else:
            internal_names = feature_names
            x_internal = x_arr

        phi = np.zeros(len(internal_names), dtype=float)
        base_value = float(np.asarray(base_est._baseline_prediction).ravel()[0])
        for tree_list in base_est._predictors:
            pred = tree_list[0]
            base_value += _tree_shap_single_tree(
                pred.nodes, pred.raw_left_cat_bitsets, x_internal, phi
            )
        raw_map = dict(zip(internal_names, map(float, phi), strict=True))
        shap_map = {f: raw_map[f] for f in feature_names}
        return base_value, shap_map, "tree_shap"

    # 3. Fallback: sensitivity against reference values in probability space
    ref = reference or {f: 0.0 for f in feature_names}
    base_prob = float(model.predict_proba(row[feature_names])[:, 1][0])
    alt_rows = [{**row.iloc[0].to_dict(), f: ref[f]} for f in feature_names]
    alt_probs = model.predict_proba(pd.DataFrame(alt_rows, columns=feature_names))[:, 1]
    shap_map = {f: float(base_prob - p) for f, p in zip(feature_names, alt_probs, strict=True)}
    return base_prob, shap_map, "reference_sensitivity"
