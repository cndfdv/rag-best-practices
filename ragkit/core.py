"""Portable retrieval unit with a citation and a stable location key."""
from dataclasses import dataclass
from hashlib import sha256
import json


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    locator: str

    @property
    def id(self) -> str:
        key = json.dumps([self.source, self.locator], ensure_ascii=False)
        return sha256(key.encode("utf-8")).hexdigest()
