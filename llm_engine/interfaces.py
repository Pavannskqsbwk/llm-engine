"""Shared interfaces and data structures for the LLM inference engine.

Cache-length convention:
    After prefill, the KV cache holds ``len(prompt)`` tokens. Each ``decode()``
    call first requires ``block_manager.append_slot(req_id)``, then feeds the
    last generated token, so the cache grows by 1 per decode call. A request
    with P prompt tokens and N new tokens performs 1 prefill + (N - 1) decodes
    and its cache peaks at P + N - 1 tokens.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class Status(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Request:
    req_id: int
    prompt_ids: List[int]
    max_new_tokens: int
    arrival_step: int = 0
    eos_id: Optional[int] = None          # None means: stop only at max_new_tokens
    output_ids: List[int] = field(default_factory=list)
    status: Status = Status.WAITING
    admit_step: Optional[int] = None      # step of FIRST admission only (never overwritten)
    finish_step: Optional[int] = None
    num_preemptions: int = 0

    @property
    def seq_len(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def is_done(self) -> bool:
        if len(self.output_ids) >= self.max_new_tokens:
            return True
        return self.eos_id is not None and len(self.output_ids) > 0 and self.output_ids[-1] == self.eos_id


@dataclass
class StepResult:
    step_idx: int
    admitted: List[int]
    preempted: List[int]
    finished: List[int]
    num_running: int
    num_waiting: int
    used_tokens: int       # tokens actually stored in cache, from block_manager.stats()
    reserved_tokens: int   # tokens of memory reserved, from block_manager.stats()


class BlockManagerBase(ABC):
    block_size: int
    num_blocks: int

    @abstractmethod
    def num_free_blocks(self) -> int: ...

    @abstractmethod
    def can_allocate(self, num_tokens: int) -> bool: ...

    @abstractmethod
    def allocate(self, req_id: int, num_tokens: int) -> List[int]: ...   # raises ValueError if req_id already allocated, MemoryError if no space

    @abstractmethod
    def can_append(self, req_id: int) -> bool: ...

    @abstractmethod
    def append_slot(self, req_id: int) -> None: ...                      # grow by exactly 1 token; MemoryError if impossible

    @abstractmethod
    def free(self, req_id: int) -> None: ...                             # ValueError if unknown req_id

    @abstractmethod
    def block_table(self, req_id: int) -> List[int]: ...

    @abstractmethod
    def num_tokens(self, req_id: int) -> int: ...

    @abstractmethod
    def stats(self) -> Dict[str, int]: ...   # keys: allocated_blocks, free_blocks, used_tokens, reserved_tokens


class RunnerBase(ABC):
    @abstractmethod
    def prefill(self, req_id: int, prompt_ids: List[int]) -> int: ...    # processes whole prompt, stores its KV, returns FIRST generated token

    @abstractmethod
    def decode(self, req_id: int, last_token: int) -> int: ...           # feeds last_token, stores its KV, returns NEXT token

    @abstractmethod
    def release(self, req_id: int) -> None: ...                          # forget request; ValueError if unknown


class SchedulerBase(ABC):
    current_step: int
    history: List[StepResult]
    requests: Dict[int, Request]

    @abstractmethod
    def add_request(self, req: Request) -> None: ...

    @abstractmethod
    def step(self) -> StepResult: ...        # performs exactly one scheduler step, appends to history, increments current_step

    @abstractmethod
    def has_unfinished(self) -> bool: ...
