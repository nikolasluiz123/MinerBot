"""Buffer circular de itens retidos antes da gravação."""
from collections import deque
from typing import Generic, TypeVar

T = TypeVar("T")


class DiscardRingBuffer(Generic[T]):
    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, capacity)
        self._items: deque[T] = deque()

    def push(self, item: T) -> T | None:
        ready = self._items.popleft() if len(self._items) >= self.capacity else None
        self._items.append(item)
        return ready

    def clear(self) -> int:
        count = len(self._items)
        self._items.clear()
        return count

    def drain(self) -> list[T]:
        items = list(self._items)
        self._items.clear()
        return items

    def __len__(self) -> int:
        return len(self._items)
