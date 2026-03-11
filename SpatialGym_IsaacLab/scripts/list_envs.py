"""List all registered SpatialGym environments."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="List SpatialGym environments.")
parser.add_argument("--keyword", type=str, default=None, help="Keyword to filter environments.")
args_cli = parser.parse_args()

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym
from prettytable import PrettyTable

import spatial_gym.figural  # noqa: F401
import spatial_gym.environmental  # noqa: F401


def main() -> None:
    """Print all SpatialGym environments."""
    table = PrettyTable(["#", "Task Name", "Entry Point"])
    table.title = "SpatialGym Environments"
    table.align["Task Name"] = "l"
    table.align["Entry Point"] = "l"

    index = 0
    for task_spec in gym.registry.values():
        if "SpatialGym-" in task_spec.id and (args_cli.keyword is None or args_cli.keyword in task_spec.id):
            table.add_row([index + 1, task_spec.id, task_spec.entry_point])
            index += 1

    print(table)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        raise e
    finally:
        simulation_app.close()
