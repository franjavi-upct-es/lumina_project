"""Article-ready simulation package.

The facade preserves the historical article-simulation import contract while
implementation concerns live in focused submodules.
"""

from .pipeline import *  # noqa: F403
from .pipeline import _bad_action_distance_stats
from .reporting import _rows_to_nested_metrics

__all__ = [name for name in globals() if not name.startswith("__")]
