"""Component registry — every swappable part registered by name."""

from typing import Dict, Any
import torch.nn as nn


class ComponentRegistry:
    def __init__(self):
        self._r: Dict[str, Dict[str, Any]] = {}

    def register(self, ctype: str, name: str, factory: Any,
                 requires: list = None):
        if ctype not in self._r:
            self._r[ctype] = {}
        self._r[ctype][name] = {'factory': factory, 'requires': requires or []}

    def build(self, ctype: str, name: str, **kwargs) -> nn.Module:
        if ctype not in self._r:
            raise KeyError(f"Unknown component type '{ctype}'. "
                           f"Available: {list(self._r)}")
        if name not in self._r[ctype]:
            raise KeyError(f"Unknown {ctype} '{name}'. "
                           f"Available: {list(self._r[ctype])}")
        entry = self._r[ctype][name]
        for pkg in entry['requires']:
            try:
                __import__(pkg.replace('-', '_'))
            except ImportError:
                raise ImportError(
                    f"Component '{name}' requires '{pkg}'. "
                    f"pip install {pkg}")
        return entry['factory'](**kwargs)

    def list_available(self, ctype: str = None) -> dict:
        if ctype:
            return {ctype: list(self._r.get(ctype, {}))}
        return {k: list(v) for k, v in self._r.items()}


registry = ComponentRegistry()
