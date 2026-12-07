import json
from datetime import datetime, timezone

import numpy as np
import pytest
import yaml

from explainvision.config import config_from_dict
from explainvision.rundir import (
    attach_log,
    close_log,
    create_run_dir,
    environment_text,
    make_run_id,
    reportability,
    write_config,
    write_metrics,
)


def test_run_id_is_timestamped_and_folder_safe():
    now = datetime(2026, 12, 7, 3, 4, 5, tzinfo=timezone.utc)
    assert make_run_id("resnet 50/x", "abcdef123456", now) == "20261207T030405Z-resnet-50-x-abcdef1"
    assert make_run_id("", None, now) == "20261207T030405Z-run"


def test_create_run_dir_refuses_to_overwrite_and_bad_ids(tmp_path):
    path = create_run_dir("r1", tmp_path)
    assert (path / "figures").is_dir()
    with pytest.raises(FileExistsError):
        create_run_dir("r1", tmp_path)
    for bad in ("../up", "a b", "", ".."):
        with pytest.raises(ValueError):
            create_run_dir(bad, tmp_path)


def test_config_round_trips_through_yaml(tmp_path):
    cfg = config_from_dict(
        {
            "model": {
                "name": "resnet50",
                "family": "torchvision",
                "constructor": "resnet50",
                "weights": "ResNet50_Weights.IMAGENET1K_V2",
                "target_layer": "layer4",
            }
        },
        source="configs/resnet50.yaml",
    )
    path = write_config(tmp_path, cfg)
    text = path.read_text()
    assert text.startswith("# Resolved config for this run. Source: configs/resnet50.yaml")
    assert config_from_dict(yaml.safe_load(text)).to_dict() == cfg.to_dict()


def test_environment_lists_libraries_device_and_revision():
    text = environment_text()
    for key in ("python:", "torch:", "captum:", "device:", "git revision:"):
        assert key in text


def test_metrics_json_turns_numpy_and_nan_into_plain_values(tmp_path):
    path = write_metrics(
        tmp_path, {"a": np.float32(0.5), "b": np.arange(3), "c": float("nan"), "d": (1, 2)}
    )
    assert json.loads(path.read_text()) == {"a": 0.5, "b": [0, 1, 2], "c": None, "d": [1, 2]}


def test_log_writes_to_the_run_dir(tmp_path):
    logger = attach_log(tmp_path)
    logger.info("hello run")
    close_log(logger)
    assert "hello run" in (tmp_path / "eval.log").read_text()


def test_reportability_lists_every_reason():
    ok, reasons = reportability(
        finished=True,
        clean_at_start=True,
        clean_at_end=True,
        incomplete_methods=[],
        random_weights=False,
    )
    assert ok and reasons == []
    ok, reasons = reportability(
        finished=False,
        clean_at_start=True,
        clean_at_end=False,
        incomplete_methods=["scorecam"],
        random_weights=True,
    )
    assert not ok
    assert len(reasons) == 4
