"""Optional: your procedure as a program. Run with `python code/dish_rack/controller.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot import call  # noqa: E402


def main():
    print(call("observe")["episode"])


if __name__ == "__main__":
    main()
