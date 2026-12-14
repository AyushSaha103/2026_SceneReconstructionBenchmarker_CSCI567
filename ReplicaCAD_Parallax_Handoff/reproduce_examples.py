"""Render exact selected starting views and their 0-to-1-meter sweeps."""

import os

os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
os.environ.setdefault("MAGNUM_LOG", "quiet")

import sample_config as config
from Helpers.team_example_renderer import TeamExampleRenderer


if __name__ == "__main__":
    TeamExampleRenderer.renderSelectedExamples(config)
