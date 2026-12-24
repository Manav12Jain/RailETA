import argparse
from importlib import import_module

COMMANDS = {
    "audit": "data",
    "features": "features",
    "train": "train",
    "evaluate": "evaluate",
    "sensitivity": "evaluate.sensitivity",
    "serve": "api",
    "app": "app",
    "compare": "train.compare",
}


def main():
    parser = argparse.ArgumentParser(prog="python -m raileta")
    parser.add_argument("action", choices=COMMANDS)
    action = parser.parse_args().action
    if action == "app":
        import subprocess
        import sys

        raise SystemExit(
            subprocess.call([sys.executable, "-m", "streamlit", "run", "app/dashboard.py"])
        )
    import_module("raileta." + COMMANDS[action]).run()


if __name__ == "__main__":
    main()
