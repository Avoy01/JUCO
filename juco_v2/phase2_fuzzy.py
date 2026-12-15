"""Phase 2: Skewness-Preserving Asymmetric Trapezoidal Fuzzy Transformer.

Given CQR intervals (L, M, U) and fuzzy core ratio eta in [0.02, 0.45]:
    a = L
    b = M - 2 * eta * (M - L)
    c = M + 2 * eta * (U - M)
    d = U

Guarantees a <= b <= M <= c <= d without clipping, preserves conditional skewness
(e.g., right-skewed lactate/bilirubin), and makes eta strictly non-degenerate in Phase 3.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


class AsymmetricTrapezoidTransformer:
    """Convert (X_sc, L, M, U) into C-contiguous float32 trapezoid arrays (a, b, c, d, is_fuzzy)."""

    def __init__(self, eta: float = 0.20):
        self.eta = float(np.clip(eta, 0.02, 0.45))

    def transform(
        self,
        X_sc: np.ndarray,
        L: np.ndarray,
        M: np.ndarray,
        U: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nan_mask = np.isnan(X_sc)

        a = np.where(nan_mask, L, X_sc).astype(np.float32)
        d = np.where(nan_mask, U, X_sc).astype(np.float32)
        m = np.where(nan_mask, M, X_sc).astype(np.float32)

        # Enforce ordering L <= M <= U safely before shoulder calculation
        m = np.clip(m, a, d)
        b = np.where(nan_mask, m - 2.0 * self.eta * (m - a), a).astype(np.float32)
        c = np.where(nan_mask, m + 2.0 * self.eta * (d - m), a).astype(np.float32)

        b = np.clip(b, a, m)
        c = np.clip(c, m, d)

        is_fuzzy = ((d - a) > 1e-6).astype(np.uint8)
        return (
            np.ascontiguousarray(a, dtype=np.float32),
            np.ascontiguousarray(b, dtype=np.float32),
            np.ascontiguousarray(c, dtype=np.float32),
            np.ascontiguousarray(d, dtype=np.float32),
            np.ascontiguousarray(is_fuzzy, dtype=np.uint8),
        )


def append_crisp_features(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    is_fuzzy: np.ndarray,
    extra_crisp: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Append additional crisp (zero-width, is_fuzzy=0) split features such as CQR epistemic widths."""
    if extra_crisp is None or extra_crisp.shape[1] == 0:
        return a, b, c, d, is_fuzzy
    ex = np.ascontiguousarray(extra_crisp, dtype=np.float32)
    z_flag = np.zeros(ex.shape, dtype=np.uint8)
    return (
        np.ascontiguousarray(np.hstack([a, ex]), dtype=np.float32),
        np.ascontiguousarray(np.hstack([b, ex]), dtype=np.float32),
        np.ascontiguousarray(np.hstack([c, ex]), dtype=np.float32),
        np.ascontiguousarray(np.hstack([d, ex]), dtype=np.float32),
        np.ascontiguousarray(np.hstack([is_fuzzy, z_flag]), dtype=np.uint8),
    )
