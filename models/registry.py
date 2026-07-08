"""
Component registry for the EOCRC transformer.
Every swappable component is registered here by name.
Config files reference components by name — no code changes needed to swap architectures.
"""

from typing import Dict, Any
import torch.nn as nn


class ComponentRegistry:
    def __init__(self):
        self._registry: Dict[str, Dict[str, Any]] = {}

    def register(self, component_type: str, name: str,
                 cls_or_factory: Any, requires: list = None):
        if component_type not in self._registry:
            self._registry[component_type] = {}
        self._registry[component_type][name] = {
            'factory' : cls_or_factory,
            'requires': requires or [],
        }

    def build(self, component_type: str, name: str, **kwargs) -> nn.Module:
        if component_type not in self._registry:
            raise KeyError(f"Unknown component type: '{component_type}'. "
                           f"Available: {list(self._registry.keys())}")
        if name not in self._registry[component_type]:
            available = list(self._registry[component_type].keys())
            raise KeyError(f"Unknown {component_type}: '{name}'. "
                           f"Available: {available}")
        entry = self._registry[component_type][name]
        for pkg in entry['requires']:
            try:
                __import__(pkg.replace('-', '_'))
            except ImportError:
                raise ImportError(
                    f"Component '{name}' requires '{pkg}'. "
                    f"Install with: pip install {pkg}")
        return entry['factory'](**kwargs)

    def list_available(self, component_type: str = None) -> dict:
        if component_type:
            return {component_type: list(
                self._registry.get(component_type, {}).keys())}
        return {k: list(v.keys()) for k, v in self._registry.items()}


# Global singleton
registry = ComponentRegistry()
