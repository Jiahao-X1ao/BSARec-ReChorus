"""ReChorus SASRec with unchanged encoder and full-catalog CE scoring.

The native reverse position indices, attention blocks, initialization and
right-padded history convention are retained.  This is not the author's BSARec
Only-A ablation, whose Transformer block and position encoding differ.
"""

import torch

from models.sequential.SASRec import SASRec
from models.sequential._course_ce import FullCatalogCEMixin


class SASRecCE(FullCatalogCEMixin, SASRec):
    def encode(self, feed_dict):
        self.check_list = []
        history = feed_dict['history_items']
        lengths = feed_dict['lengths']
        batch_size, seq_len = history.shape
        valid_his = (history > 0).long()
        positions = (lengths[:, None] - self.len_range[None, :seq_len]) * valid_his
        hidden = self.i_embeddings(history) + self.p_embeddings(positions)
        mask = torch.ones((1, 1, seq_len, seq_len), device=history.device, dtype=torch.long).tril()
        for block in self.transformer_block:
            hidden = block(hidden, mask)
        hidden = hidden * valid_his[:, :, None].float()
        return hidden[torch.arange(batch_size, device=history.device), lengths - 1, :]
