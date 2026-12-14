"""ReChorus GRU4Rec with its native packed GRU and full-catalog CE scoring."""

import torch

from models.sequential.GRU4Rec import GRU4Rec
from models.sequential._course_ce import FullCatalogCEMixin


class GRU4RecCE(FullCatalogCEMixin, GRU4Rec):
    def encode(self, feed_dict):
        self.check_list = []
        history = feed_dict['history_items']
        lengths = feed_dict['lengths']
        vectors = self.i_embeddings(history)
        sorted_lengths, order = torch.topk(lengths, k=len(lengths))
        vectors = vectors.index_select(0, order)
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            vectors, sorted_lengths.cpu(), batch_first=True)
        _, hidden = self.rnn(packed, None)
        inverse = torch.topk(order, k=len(lengths), largest=False)[1]
        return self.out(hidden[-1].index_select(0, inverse))
