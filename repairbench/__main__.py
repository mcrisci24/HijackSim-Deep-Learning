"""`python -m repairbench ...` (also the PyCharm entry point: module name `repairbench`)."""
import sys

from repairbench.cli import main

if __name__ == "__main__":
    sys.exit(main())
