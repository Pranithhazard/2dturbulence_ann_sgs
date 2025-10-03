"""
Simple configuration file parser.
Reads parameters from a text file instead of command line.
"""
from pathlib import Path
from typing import Dict, Any


def parse_config(config_path: str = "config/training_config.txt") -> Dict[str, Any]:
    """
    Parse configuration file.

    Format:
        key = value
        # comments are ignored

    Returns dict with parsed values.
    """
    config = {}

    with open(config_path, 'r') as f:
        for line in f:
            line = line.strip()

            # Skip empty lines and comments
            if not line or line.startswith('#'):
                continue

            # Parse key = value
            if '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip()

                # Remove inline comments
                if '#' in value:
                    value = value.split('#')[0].strip()

                # Type conversion
                config[key] = parse_value(value)

    return config


def parse_value(value: str) -> Any:
    """Convert string value to appropriate type."""
    value = value.strip()

    # Boolean
    if value.lower() in ('true', 'yes', '1'):
        return True
    if value.lower() in ('false', 'no', '0'):
        return False

    # None/null
    if value.lower() in ('none', 'null'):
        return None

    # Integer
    try:
        return int(value)
    except ValueError:
        pass

    # Float
    try:
        return float(value)
    except ValueError:
        pass

    # String (default)
    return value


def load_config(config_path: str = None) -> Dict[str, Any]:
    """Load config with defaults."""
    defaults = {
        'task': 'fw16_2B',
        'epochs': 100,
        'batch_size': 256,
        'learning_rate': 0.001,
        'neurons': 50,
        'patience': 20,
        'val_split': 0.1,
        'normalize': True,
        'seed': 42,
        'device': 'auto',
        'data_dir': 'data/raw',
        'save_dir': 'saved_models',
        'log_dir': 'logs'
    }

    if config_path and Path(config_path).exists():
        config = parse_config(config_path)
        # Merge with defaults
        defaults.update(config)

    return defaults