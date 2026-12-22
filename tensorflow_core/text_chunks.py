"""Pure, testable causal response chunking for compact Ori models."""
from __future__ import annotations

from typing import Sequence


def make_response_chunks(
    prefix_ids: Sequence[int],
    response_ids: Sequence[int],
    context: int,
    pad_id: int,
) -> list[tuple[list[int], list[int]]]:
    """Split a long response into supervised windows without dropping tokens.

    Each window conditions on the prompt plus as much preceding response
    history as fits. Only the new response chunk is unmasked in the target.
    The first BOS token is retained when the context has to be shortened.
    """
    if context < 3:
        raise ValueError("Context must be at least three tokens.")
    if not prefix_ids:
        raise ValueError("A response chunk requires a BOS/prompt prefix.")
    if not response_ids:
        raise ValueError("A response chunk requires at least one target token.")

    chunk_size = max(1, context // 2)
    chunks: list[tuple[list[int], list[int]]] = []

    for start in range(0, len(response_ids), chunk_size):
        target = list(response_ids[start : start + chunk_size])
        conditioning = list(prefix_ids) + list(response_ids[:start])
        max_conditioning = context - len(target)
        if max_conditioning < 1:
            raise ValueError("No context capacity remains for response conditioning.")

        if len(conditioning) > max_conditioning:
            if max_conditioning == 1:
                conditioning = conditioning[:1]
            else:
                conditioning = [
                    conditioning[0],
                    *conditioning[-(max_conditioning - 1) :],
                ]

        sequence = conditioning + target
        x = sequence[:-1]
        y = sequence[1:]
        target_start = len(conditioning)
        for index in range(len(y)):
            if index + 1 < target_start:
                y[index] = pad_id

        x.extend([pad_id] * (context - len(x)))
        y.extend([pad_id] * (context - len(y)))
        chunks.append((x[:context], y[:context]))

    return chunks
