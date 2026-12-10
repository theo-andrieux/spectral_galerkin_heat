"""simulations/main.py: run directory, visualisation hook and opt-in profiling."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

MAIN = Path(__file__).resolve().parents[2] / "simulations" / "main.py"


def _load_main():
    spec = importlib.util.spec_from_file_location("sgh_main_cli", MAIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_case(tmp_path):
    (tmp_path / "paths").mkdir()
    (tmp_path / "paths" / "scan.gcode").write_text(
        "G21\nG0 X0.1 Y0.1\nM3 S50.0\nG1 X0.3 Y0.1 F6000.0\n")
    cfg = {
        "simulation": {"backend": "cpu_linear", "duration": 2e-5, "dt": 2e-6},
        "domain": {"size": [4e-4, 2e-4, 1e-4], "mesh": [16, 8, 8]},
        "material": {"name": "316L", "rho": 7957.5, "k": 13.851, "Cp": 497.89, "T0": 293.0},
        "laser": {"radius": 30e-6, "absorptivity": 0.3, "power_nominal": 50.0,
                  "path": {"type": "gcode", "file": "scan.gcode",
                           "initial_position": [0.1, 0.1]}},
        "io": {"output_root": str(tmp_path / "out"), "run_tag": "cli",
               "output_interval": None, "at_end": ["full_volume"]},
    }
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.integration
def test_main_returns_run_dir_and_runs_visualisation(tmp_path, monkeypatch, capsys):
    # --viz renders the configured slice planes of the final step. 
    import matplotlib.pyplot as plt

    from spectral_galerkin_heat.io_utils import slices

    case = _write_case(tmp_path)
    cfg = yaml.safe_load(case.read_text())
    cfg["io"]["slice_planes"] = [{"name": "top", "normal": "z", "width": 2e-4, "height": 1e-4}]
    case.write_text(yaml.safe_dump(cfg))

    rendered = []
    real_plot = slices._plot_meltpool
    def spy(U, V, T_grid, *args, **kw):
        rendered.append(np.asarray(T_grid))
        return real_plot(U, V, T_grid, *args, **kw)
    monkeypatch.setattr(slices, "_plot_meltpool", spy)
    monkeypatch.setattr("sys.argv", ["main.py", str(case), "--viz"])

    main_mod = _load_main()
    run_dir = main_mod.main()
    plt.close("all")

    assert run_dir is not None and Path(run_dir).is_dir()
    images = sorted((Path(run_dir) / "slices").glob("slice_top_step*.png"))
    assert [p.name for p in images] == ["slice_top_step000010.png"]
    assert len(rendered) == 1 and not np.isnan(rendered[0]).any()
    assert not (Path(run_dir) / "diagnostics" / "profiler.txt").exists()
    assert "cumtime" not in capsys.readouterr().out


@pytest.mark.integration
def test_viz_without_slice_planes_warns_and_renders_nothing(tmp_path, monkeypatch, caplog):
    # Same convention as the run's IO: no io.slice_planes, no slice images.
    monkeypatch.setattr("sys.argv", ["main.py", str(_write_case(tmp_path)), "--viz"])

    run_dir = _load_main().main()

    assert "No io.slice_planes configured; nothing to render." in caplog.text
    assert not list((Path(run_dir) / "slices").glob("*.png"))


@pytest.mark.integration
def test_profile_flag_writes_report_to_run_dir(tmp_path, monkeypatch):
    main_mod = _load_main()
    monkeypatch.setattr("sys.argv",
                        ["main.py", str(_write_case(tmp_path)), "--no-viz", "--profile"])

    run_dir = main_mod.main_profiled()

    report = Path(run_dir) / "diagnostics" / "profiler.txt"
    assert report.is_file() and "cumtime" in report.read_text()
