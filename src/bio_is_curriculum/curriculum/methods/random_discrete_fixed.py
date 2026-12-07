"""Random phase order with the BIOIS final eligible set held fixed."""
from __future__ import annotations

import numpy as np

from bio_is_curriculum.curriculum.class_balance import per_class_low_quantile_mask
from bio_is_curriculum.curriculum.methods.random_discrete import RandomDiscreteCurriculum


class RandomDiscreteFixedCurriculum(RandomDiscreteCurriculum):
    """Randomly order phases while preserving BIOIS masks' membership and sizes."""

    METHOD_ID = "random_discrete_fixed"

    def _phase_masks(self, r, e, y):
        if self._e_biois is None:
            raise RuntimeError("BIOIS signal not set; call _extract_signals() first.")

        low_mask = per_class_low_quantile_mask(self._e_biois, y, self.q_low)
        mid_mask = per_class_low_quantile_mask(self._e_biois, y, self.q_mid)
        hard_mask = per_class_low_quantile_mask(self._e_biois, y, self.q_high)

        # Keep the exact BIOIS eligible set and phase quotas, but assign each
        # class's eligible instances by the random difficulty order.
        random_masks = []
        for target_mask in (low_mask, mid_mask):
            mask = np.zeros(len(y), dtype=bool)
            for cls in np.unique(y):
                cls_idx = np.flatnonzero(y == cls)
                eligible = cls_idx[hard_mask[cls_idx]]
                n_target = int(target_mask[cls_idx].sum())
                ordered = eligible[np.argsort(e[eligible], kind="stable")]
                mask[ordered[:n_target]] = True
            random_masks.append(mask)

        return random_masks[0], random_masks[1], hard_mask
