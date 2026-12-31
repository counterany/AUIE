"""Resolve named experiments against the full model defaults."""
import json
from pathlib import Path

PRESETS = json.loads(Path(__file__).with_name("experiments.json").read_text())
DEFAULTS = dict(scan="snake", cache="full", ccb="ugw", loss="tpl")


def resolve(name):
    overrides = PRESETS[name]
    unknown = overrides.keys() - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown options {unknown}")
    config = {**DEFAULTS, **overrides}
    loss = config.pop("loss")
    return config, loss
