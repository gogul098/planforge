"""The "clean" option tidies a noisy wall mask into joined, aligned walls; off = the raw projection."""
import contextlib
import io
import os
import sys

import numpy as np

os.environ.update(P3D_NO_MAIN="1", P3D_NO_INSTALL="1", MPLBACKEND="Agg")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))

import pipeline as P  # noqa: E402

S = 0.025


def noisy_house():
    room = np.full((900, 1400), 3, np.uint8)
    icon = np.zeros_like(room)
    room[100:110, 100:1300] = 2
    room[790:800, 100:1300] = 2
    room[100:800, 100:110] = 2
    room[100:800, 1290:1300] = 2
    room[110:450, 700:710] = 2          # interior wall broken by the model...
    room[456:790, 702:712] = 2          # ...6 px gap, 2 px off line
    return room, icon


def convert(assist):
    old = P.ASSIST
    P.ASSIST = set(assist)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            v = P.vectorise(*noisy_house(), None)
            sol = P.uniform_sol(v, S, "test")
            return P.build_plan(v, sol, [], noisy_house()[0])
    finally:
        P.ASSIST = old


def test_clean_option_defaults_on():
    import server
    assert server.clean_options("{}")["clean"] is True
    assert server.clean_options('{"clean": false}')["clean"] is False


def test_clean_joins_broken_wall():
    import server
    raw, clean = convert(()), convert(server.CLEAN_ASSIST)
    loose = lambda plan: sum(not j for w in plan["walls"] for j in w["joined"])
    assert loose(raw) > 0 and len(raw["walls"]) == 6          # raw keeps the model's break
    assert loose(clean) == 0 and len(clean["walls"]) == 5      # one interior wall, every end joined
    assert {w["thickness"] for w in clean["walls"]} <= set(P.WALL_THICKNESSES)
