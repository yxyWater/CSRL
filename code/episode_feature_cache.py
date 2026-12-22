"""Reuse image features during evaluation with the original per-role batch sizes."""

from copy import copy

import torch


class EpisodeFeatureCache:
    @classmethod
    def for_evaluation(cls, bank, device, encode, ways, shot, queries, world_size, episodes):
        if device.type != "cuda" or world_size != 1 or episodes < 50:
            return None
        try:
            return cls(bank, device, encode, ways * shot, ways * queries)
        except torch.OutOfMemoryError:
            print("[eval] feature cache did not fit on the GPU; using per-episode encoding", flush=True)
        torch.cuda.empty_cache()
        return None

    def __init__(self, bank, device, encode, support_count, query_count):
        self.device = device
        self.images = torch.cat([bank.cls2tensor[name] for name in bank.classes])
        self.index_bank = copy(bank)
        self.index_bank.cls2tensor = {}
        offset = 0
        for name in bank.classes:
            end = offset + len(bank.cls2tensor[name])
            self.index_bank.cls2tensor[name] = torch.arange(offset, end)
            offset = end
        self.support = self._encode(encode, support_count)
        self.query = self._encode(encode, query_count)

    def _encode(self, encode, batch_size):
        chunks = []
        for batch in self.images.split(batch_size):
            count = len(batch)
            # Keep cuDNN's batch shape identical to the uncached episode path.
            if count < batch_size:
                batch = torch.cat((batch, batch[-1:].expand(batch_size - count, -1, -1, -1)))
            chunks.append(tuple(part[:count] for part in encode(batch.to(self.device))))
        return tuple(torch.cat(parts) for parts in zip(*chunks))

    def gather(self, support, query):
        support, query = support.to(self.device), query.to(self.device)
        return (tuple(part.index_select(0, support) for part in self.support),
                tuple(part.index_select(0, query) for part in self.query))

    def reference(self, model, support, query, ways, shot):
        return model(self.images[support].to(self.device), self.images[query].to(self.device), ways, shot)

    def score(self, model, support, query, ways, shot, verify):
        logits = model.score_maps(*self.gather(support, query), ways, shot)
        if verify:
            original = self.reference(model, support, query, ways, shot)
            if not torch.equal(logits, original):
                print("[eval] cached logits differ; using per-episode encoding", flush=True)
                return original, False
        return logits, True
