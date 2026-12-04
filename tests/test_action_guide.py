"""Checks of the action labels (datatools.action_guide) on hand-made episodes at RAW_FPS.

Usage: python -m tests.test_action_guide (or pytest tests)
"""

import numpy as np

from datatools.action_guide import certain_actors, intended_receiver, performed_target, scene_action
from datatools.config import N_AGENTS, OBS_LEN, RAW_FPS

N_FRAMES = 200
T_OBS, T_END = 45, N_FRAMES - 1  # the last observed and the last frame of the scene
PLACES = {"ball": (0, 0), "home_1": (0, 0), "home_2": (15, 1), "home_3": (0, 10), "away_1": (10, 0)}


def episode(runs: dict) -> tuple:
    """Labels (N_FRAMES,) with a possessor over each run {(first, last): label} and positions that stay at PLACES."""
    labels = np.full(N_FRAMES, None, dtype=object)
    for (first, last), label in runs.items():
        labels[first : last + 1] = label
    xy = {p: np.tile(np.array(place, dtype=float), (N_FRAMES, 1)) for p, place in PLACES.items()}
    return labels, xy


def action_of(labels, xy, events) -> dict:
    return scene_action(labels, xy, events, T_OBS, T_END, N_FRAMES - 1)


def test_intended_receiver_is_the_teammate_along_the_pass():
    start, end = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    # beyond the end on its line; nearer to the start than the end (weighted down); square to the pass
    teammates = np.array([[15.0, 1.0], [5.0, 0.5], [0.0, 10.0]])
    assert intended_receiver(start, end, teammates) == 0
    assert intended_receiver(start, end, teammates[1:]) == 0  # the nearer one still beats one off the line
    assert intended_receiver(start, end, teammates[2:]) == -1  # nobody within 45 degrees of the line
    assert intended_receiver(start, end, teammates[2:], max_angle=95) == 0


def test_a_pass_to_a_teammate():
    labels, xy = episode({(30, 69): "home_1", (80, 99): "home_2"})
    action = action_of(labels, xy, {(69, "home_1"): "pass"})
    assert (action["actor"], action["target"], action["label"]) == ("home_1", "home_2", "pass")
    assert action["anchor_delay"] == 0 and np.isclose(action["hold"], (69 - T_OBS) / RAW_FPS)
    assert action["release"] == "pass"


def test_the_actor_of_a_ball_in_flight_is_its_next_possessor():
    labels, xy = episode({(10, 19): "home_3", (60, 69): "home_2", (80, 99): "home_1"})
    action = action_of(labels, xy, {(19, "home_3"): "pass", (69, "home_2"): "pass"})
    assert (action["actor"], action["target"], action["label"]) == ("home_2", "home_1", "pass")
    assert np.isclose(action["anchor_delay"], (60 - T_OBS) / RAW_FPS)


def test_dribbles_by_time_and_by_distance():
    labels, xy = episode({(30, 109): "home_1", (120, 139): "home_2"})  # held for 2.56 s after the observation
    action = action_of(labels, xy, {(109, "home_1"): "pass"})
    assert (action["target"], action["label"]) == ("home_1", "dribble")

    labels, xy = episode({(30, 80): "home_1", (90, 99): "home_2"})  # 1.4 s, but after a 6 m run
    xy["home_1"][T_OBS : T_OBS + 26] = np.linspace([0, 0], [6, 0], 26)  # 6 m in the first second
    xy["home_1"][T_OBS + 26 :] = [6, 0]
    action = action_of(labels, xy, {(80, "home_1"): "pass"})
    assert (action["target"], action["label"]) == ("home_1", "dribble") and action["max_disp"] >= 5


def test_a_failed_pass_is_labelled_with_its_intended_teammate():
    labels, xy = episode({(30, 49): "home_1", (70, 89): "away_1"})
    action = action_of(labels, xy, {(49, "home_1"): "pass"})
    assert (action["actor"], action["target"], action["label"]) == ("home_1", "home_2", "failed_pass")

    labels, xy = episode({(30, 49): "home_1", (70, 89): "away_1"})  # a substitute off the pitch is no candidate
    xy["home_4"] = np.full((N_FRAMES, 2), np.nan)
    assert action_of(labels, xy, {(49, "home_1"): "pass"})["target"] == "home_2"

    labels, xy = episode({(30, 49): "home_1", (70, 89): "out_bottom"})  # out: the ball where it went is the end
    xy["ball"][70] = [10, 0]
    assert action_of(labels, xy, {(49, "home_1"): "pass"})["target"] == "home_2"


def test_losses_are_dribbles_and_shots_or_last_touches_are_not_guided():
    labels, xy = episode({(30, 59): "home_1", (61, 79): "away_1"})  # the ball taken with no event of the actor
    action = action_of(labels, xy, {})
    assert (action["target"], action["label"], action["release"]) == ("home_1", "lost", "?->opp")

    for event, label in (("shot", "shot"), ("interception", "unclear"), ("dispossessed", "lost")):
        labels, xy = episode({(30, 59): "home_1", (70, 79): "away_1"})
        action = action_of(labels, xy, {(59, "home_1"): event})
        assert action["label"] == label and (action["actor"] is None) == (label != "lost")


def test_no_actor_without_a_player_on_the_ball_in_the_scene():
    labels, xy = episode({(10, 40): "home_1"})
    assert action_of(labels, xy, {})["label"] == "no_actor"
    labels, xy = episode({(10, 40): "home_1", (50, 60): "out_left"})
    assert action_of(labels, xy, {})["label"] == "no_actor"


def scene_arrays(seq_len: int = 40) -> tuple:
    """Positions (T, N, 2) of a 5 fps scene with the ball and player 1 at the origin and every other player far up
    the pitch, square to passes along y = 0."""
    pos = np.zeros((seq_len, N_AGENTS, 2))
    pos[:, 2:, 1] = 30.0
    return pos, np.zeros(seq_len, dtype=int)


def test_certain_actors_from_the_last_observed_frame():
    last = OBS_LEN - 1
    scenes, poss = np.zeros((4, 40, N_AGENTS, 4)), np.zeros((4, 40), dtype=int)
    scenes[:, :, 1:, 1] = 30.0
    scenes[0, last, 0, :2], poss[0, last] = [0.5, 30.0], 1  # the ball at the feet of its observed possessor
    for k in (1, 2, 3):  # a ball let go by player 1, 3 m on at 15 m/s towards player 2 (10 m from player 1)
        scenes[k, last, 0], scenes[k, last, 1, :2], poss[k, last] = [3.0, 0.0, 15.0, 0.0], [0.0, 0.0], 1
        scenes[k, last, 2, :2] = [10.0, 0.0]
    scenes[2, last, 13, :2] = [10.0, 0.5]  # an opponent as near as player 2: not certain
    scenes[3, last, 0, 2], scenes[3, last, 2, 0] = 3.0, 20.0  # too slow to meet anybody within a second
    assert certain_actors(scenes, poss).tolist() == [1, 2, 0, 0]


def test_performed_targets_without_events():
    last, fps = OBS_LEN - 1, 5
    pos, poss = scene_arrays()
    poss[last : last + 3], poss[last + 5 :] = 1, 2
    assert performed_target(pos, poss, 1, fps) == 2  # a pass
    pos, poss = scene_arrays()
    poss[last : last + 15] = 1
    assert performed_target(pos, poss, 1, fps) == 1  # kept for 3 s
    pos, poss = scene_arrays()
    poss[last : last + 2], poss[last + 5 :] = 1, 13
    pos[:, 13], pos[:, 2] = [10.0, 0.0], [15.0, 1.0]
    assert performed_target(pos, poss, 1, fps) == 2  # cut out: the teammate along the pass
    pos[:, 13] = [2.0, 0.0]
    assert performed_target(pos, poss, 1, fps) == 1  # taken off the actor
    pos, poss = scene_arrays()
    poss[last + 2 :] = 3
    assert performed_target(pos, poss, 1, fps) == -1  # another player on the ball first
    poss[last], poss[last + 1 : last + 3], poss[last + 3 :] = 5, 0, 1
    assert performed_target(pos, poss, 1, fps) == 1  # the observed possessor lets it go to the actor, who keeps it


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
