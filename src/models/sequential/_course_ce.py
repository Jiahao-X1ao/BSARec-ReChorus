"""Full-catalog scoring shared by the course's sequential recommenders.

Item zero is a padding ID.  It remains in score_all's output for compatibility
with ReChorus item IDs, and is explicitly excluded from the CE denominator.
"""

import torch
import torch.nn.functional as F


class FullCatalogCEMixin:
    reader = 'CourseSeqReader'
    runner = 'CourseRunner'

    def score_all(self, feed_dict):
        """Return [batch, n_items] logits, including the padding column."""
        return self.encode(feed_dict) @ self.i_embeddings.weight.transpose(0, 1)

    def forward(self, feed_dict):
        representation = self.encode(feed_dict)
        candidates = feed_dict['item_id']
        if candidates.ndim == 1:
            candidates = candidates[:, None]
        prediction = (representation[:, None, :] * self.i_embeddings(candidates)).sum(-1)
        return {'prediction': prediction}

    def ce_loss(self, feed_dict, targets=None):
        if targets is None:
            targets = feed_dict['target_id'] if 'target_id' in feed_dict else feed_dict['item_id']
            if targets.ndim == 2:
                targets = targets[:, 0]
        return self.loss({'all_scores': self.score_all(feed_dict), 'target': targets})

    def loss(self, out_dict):
        """Use explicit full logits; never silently apply inherited BPR loss."""
        if 'all_scores' not in out_dict or 'target' not in out_dict:
            raise ValueError('CE requires all_scores and target; use score_all or ce_loss.')
        targets = out_dict['target'].long().reshape(-1)
        logits = out_dict['all_scores']
        if logits.ndim != 2 or logits.shape[0] != targets.shape[0]:
            raise ValueError('Expected logits [batch, n_items] and one target per history.')
        if torch.any(targets < 1) or torch.any(targets >= logits.shape[1]):
            raise ValueError('CE targets must be real item IDs in [1, n_items).')
        return F.cross_entropy(logits[:, 1:], targets - 1)
