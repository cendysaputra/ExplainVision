import subprocess
import sys

import explainvision
from explainvision.cli import main


def test_version_is_a_string():
    assert isinstance(explainvision.__version__, str)
    assert explainvision.__version__.count(".") == 2


def test_cli_without_arguments_prints_help(capsys):
    assert main([]) == 0
    assert "explainvision" in capsys.readouterr().out


def test_module_entry_point_reports_version():
    result = subprocess.run(
        [sys.executable, "-m", "explainvision", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert explainvision.__version__ in result.stdout
