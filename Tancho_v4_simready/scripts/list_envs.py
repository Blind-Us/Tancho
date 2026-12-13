"""List the tasks registered by ``tancho_v4_lab`` (``tasks/__init__.py``).

    python scripts/list_envs.py
"""

import argparse

parser = argparse.ArgumentParser(description="List Tancho Isaac Lab tasks.")
parser.add_argument("--keyword", type=str, default=None, help="Only tasks whose name contains this text.")
args_cli = parser.parse_args()

import gymnasium as gym
from prettytable import PrettyTable

import tancho_v4_lab.tasks  # noqa: F401


def main():
    table = PrettyTable(["#", "Task", "Config"])
    table.title = "Tancho tasks"
    table.align["Task"] = "l"
    table.align["Config"] = "l"
    n = 0
    for spec in gym.registry.values():
        entry = str(spec.kwargs.get("env_cfg_entry_point", ""))
        if entry.startswith("tancho_v4_lab.") and (args_cli.keyword is None or args_cli.keyword in spec.id):
            n += 1
            table.add_row([n, spec.id, entry.rsplit(".", 1)[-1]])
    print(table)


if __name__ == "__main__":
    main()
