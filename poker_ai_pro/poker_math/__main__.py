import argparse
import json
from fractions import Fraction

from . import __version__
from .examples import all_examples


def encode(value):
    if isinstance(value, Fraction):
        return {"fraction": str(value), "decimal": float(value)}
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


parser = argparse.ArgumentParser(prog="python -m poker_ai_pro.poker_math")
parser.add_argument("--version", action="version", version=__version__)
parser.add_argument("command", choices=("examples",))
parser.parse_args()
print(json.dumps(all_examples(), default=encode, ensure_ascii=True))
