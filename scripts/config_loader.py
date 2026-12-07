#!/usr/bin/env python
"""Configuration loader with YAML include support.

This module provides a YAML loader that supports the !include tag for
composing configurations from multiple files. This enables modular
config organization where base settings are defined once and reused.

Usage:
    from scripts.config_loader import load_config

    # Load a config that may use !include tags
    cfg = load_config("data/networks/morganfield/configs/1_mlp_ppo_small_md.yaml")

Example config with includes (per-network MD training configs):
    # data/networks/morganfield/configs/1_mlp_ppo_small_md.yaml
    seed: 42
    run:
      name: morganfield_mlp_small
      output_dir: runs/morganfield

    # Sibling-local includes (resolve relative to the config file)
    env: !include env.yaml
    scenarios: !include scenarios.yaml

    # Inlined PPO + learner + network blocks
    ppo: {...}
    network: {...}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import yaml


class IncludeLoader(yaml.SafeLoader):
    """YAML loader that supports !include tag for file inclusion.

    The !include tag inserts the contents of another YAML file.
    Paths are resolved relative to the including file's directory.

    Supports two modes:
    1. Direct include: `env: !include base/env.yaml`
       - Replaces the key's value with the included file's contents

    2. Nested include: `!include base/env.yaml` at the env key level
       - If the included file has a single top-level key matching the
         target key, it extracts just that value
    """

    def __init__(self, stream):
        super().__init__(stream)
        self._base_path = Path(stream.name).parent.resolve()

    def include(self, node: yaml.Node) -> Any:
        """Handle !include tag by loading the referenced file."""
        # Get the relative path from the node
        relative_path = self.construct_scalar(node)

        # Resolve to absolute path relative to the current file
        include_path = (self._base_path / relative_path).resolve()

        if not include_path.exists():
            raise FileNotFoundError(
                f"Include file not found: {include_path}\n"
                f"Referenced from: {self._base_path}"
            )

        # Load the included file with the same loader
        with open(include_path, 'r') as f:
            return yaml.load(f, Loader=IncludeLoader)


# Register the !include constructor
IncludeLoader.add_constructor('!include', IncludeLoader.include)


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML configuration file with !include support.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing the loaded configuration.

    Raises:
        FileNotFoundError: If the config file or any included file doesn't exist.
        yaml.YAMLError: If the YAML is malformed.
    """
    config_path = Path(config_path).resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
        return yaml.load(f, Loader=IncludeLoader) or {}
