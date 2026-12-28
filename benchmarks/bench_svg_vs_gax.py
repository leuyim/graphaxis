#!/usr/bin/env python3
"""Convenience wrapper running the reproducible SVG vs GraphAxis `.gax` benchmark."""

from graphaxis.cli import main
import sys

if __name__ == "__main__":
    sys.exit(main(["bench-ir", *sys.argv[1:]]))
