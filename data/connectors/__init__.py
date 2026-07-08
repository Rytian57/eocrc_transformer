from .base  import EHRConnector
from .aou   import AoUConnector
from .washu import WashUConnector


def get_connector(config: dict) -> EHRConnector:
    """Factory: returns the right connector for the environment."""
    env = config.get('environment', 'aou').lower()
    if env == 'aou':
        return AoUConnector(config)
    elif env == 'washu':
        return WashUConnector(config)
    else:
        raise ValueError(f"Unknown environment: '{env}'. Must be: aou | washu")

__all__ = ['EHRConnector', 'AoUConnector', 'WashUConnector', 'get_connector']
