"""Runs episodes in CoppeliaSim without ROS 2: the same classes of the nodes, in one process.

It is the simplest way to study the port, and to separate a problem of the scene from one of ROS:

    python -m coppelia_ros2_port.run_local --method orca --scenario H_env2 --real-time
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import fields
from typing import Any

from coppelia_ros2_port.coppelia_scene import CoppeliaScene
from coppelia_ros2_port.episode import DRIVES, Episode, Scene, summary
from coppelia_ros2_port.team_controller import TeamController
from coppelia_ros2_port.world import EpisodeOptions


def run_episode(
    options: EpisodeOptions, make_scene: Callable[[], Scene], **episode_options: Any
) -> Episode:
    """Runs one episode to the end. The caller reads its result."""
    controller = TeamController(options)  # first: an invalid method does not touch the scene
    episode = None
    try:
        episode = Episode(options, make_scene(), **episode_options)
        while not episode.finished:
            episode.step(controller.decide(episode.states()))
        episode.collector.decision_times_ms = controller.decision_times_ms
        return episode
    finally:
        controller.close()
        if episode is not None:
            episode.close()


def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for option in fields(EpisodeOptions):
        parser.add_argument(
            f"--{option.name.replace('_', '-')}",
            type=type(option.default),
            default=option.default,
            help=f"default: {option.default}",
        )
    parser.add_argument("--drive", choices=DRIVES, default=DRIVES[0])
    parser.add_argument("--real-time", action="store_true", help="do not run faster than time")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=23000)
    parser.add_argument("--output", help="JSON of the result")
    given = vars(parser.parse_args(args))
    options = EpisodeOptions(**{f.name: given[f.name] for f in fields(EpisodeOptions)})
    episode = run_episode(
        options,
        lambda: CoppeliaScene(given["host"], given["port"]),
        drive=given["drive"],
        real_time=given["real_time"],
    )
    print(summary(episode.result()))
    print(f"Result: {episode.save_result(given['output'])}")


if __name__ == "__main__":
    main()
