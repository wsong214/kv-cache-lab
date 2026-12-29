"""Batch-one KV storage for the Transformers 4.51 Qwen2 attention path."""

from copy import copy
from dataclasses import dataclass

import torch
from transformers.cache_utils import Cache


@dataclass(frozen=True)
class CacheLayout:
    layers: int
    heads: int
    head_dim: int
    total_tokens: int
    sinks: int

    @property
    def fp16_bytes_per_token(self):
        return 2 * self.layers * self.heads * self.head_dim * 2

    @property
    def int8_bytes_per_token(self):
        return 2 * self.layers * self.heads * (self.head_dim + 2)

    @property
    def shared_budget_bytes(self):
        # Round up to a whole FP16 slot if the requested length needs it.
        compact_bytes = self.total_tokens * self.int8_bytes_per_token
        slot = self.fp16_bytes_per_token
        return ((compact_bytes + slot - 1) // slot) * slot

    def capacity(self, strategy):
        if strategy == "eviction":
            return self.shared_budget_bytes // self.fp16_bytes_per_token
        return self.total_tokens


class LabCache(Cache):
    def __init__(self, layout, strategy, device):
        super().__init__()
        self.strategy = strategy
        self.capacity = layout.capacity(strategy)
        self.sinks = layout.sinks if strategy == "eviction" else 0
        self.window = self.capacity - self.sinks
        self.quantized = strategy == "compression"
        self.evicts = strategy == "eviction"
        self.seen = 0
        self.positions = torch.arange(layout.total_tokens, device=device)
        shape = (2, layout.layers, 1, layout.heads, self.capacity, layout.head_dim)
        dtype = torch.int8 if self.quantized else torch.float16
        self.data = torch.empty(shape, dtype=dtype, device=device)
        self.scales = (
            torch.empty((*shape[:-1], 1), dtype=torch.float16, device=device)
            if self.quantized else None
        )
        limit = (layout.total_tokens * layout.fp16_bytes_per_token
                 if strategy == "full" else layout.shared_budget_bytes)
        if self.storage_bytes > limit:
            raise RuntimeError("Cache exceeds its storage budget")

    def fork(self):
        """Branch at a forward boundary while sharing immutable token positions."""
        branch = copy(self)
        branch.data = self.data.clone()
        if self.scales is not None:
            branch.scales = self.scales.clone()
        return branch

    @property
    def storage_bytes(self):
        return self.data.nbytes + (self.scales.nbytes if self.scales is not None else 0)

    def get_seq_length(self, layer_idx=0):
        return min(self.seen, self.capacity)

    def get_max_cache_shape(self):
        return self.capacity

    def prepare(self, count):
        """Plan writes and build a mask in the order update() returns keys."""
        start, end = self.seen, self.seen + count
        if count < 1 or end > self.positions.numel():
            raise ValueError("Forward step exceeds the planned context length")
        if self.evicts and count > self.window:
            raise ValueError("Prefill chunks must fit in the recent-token window")
        self.old_length = min(start, self.capacity)
        self.length = min(end, self.capacity)
        self.pending_end = end
        self.spans = []
        position = start
        while position < end:
            if not self.evicts or position < self.sinks:
                slot = position
                boundary = self.sinks if self.evicts else self.capacity
            else:
                slot = self.sinks + (position - self.sinks) % self.window
                boundary = self.capacity
            width = min(end - position, boundary - slot)
            self.spans.append((slice(slot, slot + width),
                               slice(position - start, position - start + width)))
            position += width

        queries = self.positions[start:end]
        # Before overwriting, preserve the old layer just long enough for
        # early queries in a wrapping chunk to attend to their own window.
        self.wrap_chunk = self.evicts and end > self.capacity and count > 1
        if count == 1:
            return queries, None

        if self.wrap_chunk:
            old_slots = self.positions[:self.old_length]
            previous = torch.where(
                old_slots < self.sinks,
                old_slots,
                start - 1 - ((start - 1 - old_slots) % self.window),
            ) if start >= self.capacity else old_slots
            keys = torch.cat((previous, queries))
        else:
            keys = self.positions[:self.length]

        allowed = keys <= queries[:, None]
        if self.evicts:
            allowed &= (keys < self.sinks) | (keys > queries[:, None] - self.window)
        mask = torch.zeros(allowed.shape, dtype=torch.float16, device=queries.device)
        return queries, mask.masked_fill_(~allowed, torch.finfo(mask.dtype).min)[None, None]

    def finish(self):
        self.seen = self.pending_end

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        return (
            self._store(0, layer_idx, key_states),
            self._store(1, layer_idx, value_states),
        )

    def _store(self, kind, layer, states):
        buffer = self.data[kind, layer]
        if self.wrap_chunk:
            attention_states = torch.cat((buffer[..., :self.old_length, :], states), dim=-2)
        if self.quantized:
            scale_buffer = self.scales[kind, layer]
            values = states.float()
            # Use the rounded FP16 scale for both encoding and decoding.
            scales = (values.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(2**-24)
            scales = scales.to(torch.float16)
            states = (values / scales.float()).round().clamp_(-127, 127).to(torch.int8)
        for dst, src in self.spans:
            buffer[..., dst, :] = states[..., src, :]
            if self.quantized:
                scale_buffer[..., dst, :] = scales[..., src, :]
        used = buffer[..., :self.length, :]
        if self.quantized:
            return used.to(torch.float16) * scale_buffer[..., :self.length, :]
        if self.wrap_chunk:
            return attention_states
        return used
