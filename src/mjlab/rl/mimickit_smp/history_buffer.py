from __future__ import annotations

from collections.abc import Sequence

import torch

from mjlab.utils.buffers import CircularBuffer

from .types import PriorRawFrame, PriorRawWindow


class PriorRawFrameHistoryBuffer:
  """Maintains chronological raw-frame history for MimicKit-style window assembly."""

  def __init__(self, window_length: int, batch_size: int, device: str):
    self.window_length = window_length
    self.batch_size = batch_size
    self.device = device
    self._buffers: dict[str, CircularBuffer] = {}

  def append(self, frame: PriorRawFrame) -> None:
    if not self._buffers:
      self._initialize_buffers(frame)

    for key, tensor in frame.items():
      self._buffers[key].append(tensor)

  def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
    for buffer in self._buffers.values():
      buffer.reset(batch_ids=env_ids)

  def warmup_mask(self) -> torch.Tensor:
    if not self._buffers:
      return torch.ones(self.batch_size, dtype=torch.bool, device=self.device)
    return self.current_length < self.window_length

  @property
  def current_length(self) -> torch.Tensor:
    if not self._buffers:
      return torch.zeros(self.batch_size, dtype=torch.long, device=self.device)
    first_buffer = next(iter(self._buffers.values()))
    return first_buffer.current_length

  def window(self) -> PriorRawWindow:
    if not self._buffers:
      raise RuntimeError("History buffer not initialized. Call append() first.")
    return {key: buffer.buffer for key, buffer in self._buffers.items()}  # type: ignore[return-value]

  def _initialize_buffers(self, frame: PriorRawFrame) -> None:
    for key, tensor in frame.items():
      self._buffers[key] = CircularBuffer(
        max_len=self.window_length,
        batch_size=self.batch_size,
        device=self.device,
      )
      # CircularBuffer infers feature shape and dtype from the first append.
