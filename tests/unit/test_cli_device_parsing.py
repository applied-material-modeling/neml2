# Copyright 2024, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: NEML2 -- the New Engineering material Model Library, version 2
# By: Argonne National Laboratory
# OPEN SOURCE LICENSE (MIT)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Argparse-level device parsing for neml2-compile and neml2-run.

Verifies that the accelerator-family generalization (XPU/HIP/MPS in addition
to CPU/CUDA) is wired at the CLI without breaking the existing CPU/CUDA
behavior. These tests never invoke the compile step; they only exercise the
argument parser and the shared ``_accelerator`` validator, so they run on any
host regardless of installed torch backends.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from neml2._accelerator import KNOWN_FAMILIES


class TestNeml2CompileDeviceChoices:
    def test_default_is_cpu(self):
        from neml2.cli.aoti_compile import _build_arg_parser

        parser = _build_arg_parser()
        args = parser.parse_args(["input.i", "--model", "m"])
        assert args.device == ["cpu"]

    @pytest.mark.parametrize("fam", KNOWN_FAMILIES)
    def test_each_family_is_accepted(self, fam):
        from neml2.cli.aoti_compile import _build_arg_parser

        parser = _build_arg_parser()
        args = parser.parse_args(["input.i", "--model", "m", "--device", fam])
        assert args.device == [fam]

    def test_batch_max_defers_to_device_default_and_overrides(self):
        from neml2.cli.aoti_compile import _build_arg_parser

        parser = _build_arg_parser()
        # None defers to the per-device default (neml2._accelerator.default_batch_max)
        assert parser.parse_args(["input.i", "--model", "m"]).batch_max is None
        args = parser.parse_args(["input.i", "--model", "m", "--batch-max", "4096"])
        assert args.batch_max == 4096

    def test_multiple_devices_accepted(self):
        from neml2.cli.aoti_compile import _build_arg_parser

        parser = _build_arg_parser()
        args = parser.parse_args(["input.i", "--model", "m", "--device", "cpu", "cuda", "xpu"])
        assert args.device == ["cpu", "cuda", "xpu"]

    def test_rejects_unknown_family(self):
        from neml2.cli.aoti_compile import _build_arg_parser

        parser = _build_arg_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["input.i", "--model", "m", "--device", "foo"])

    def test_rejects_indexed_form_on_compile(self):
        # `neml2-compile` targets a device *family* (one binary per family), so
        # indexed forms are not accepted here -- argparse's `choices` enforces
        # bare family names. Indexed forms belong to `neml2-run` (runtime pin).
        from neml2.cli.aoti_compile import _build_arg_parser

        parser = _build_arg_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["input.i", "--model", "m", "--device", "cuda:0"])


class TestNeml2RunDeviceParsing:
    def test_default_is_cpu(self):
        from neml2.cli.run import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["input.i", "driver"])
        assert args.device == "cpu"

    @pytest.mark.parametrize("fam", KNOWN_FAMILIES)
    def test_each_family_is_accepted(self, fam):
        from neml2.cli.run import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["input.i", "driver", "--device", fam])
        assert args.device == fam

    @pytest.mark.parametrize("spec", ["cuda:0", "cuda:1", "xpu:0"])
    def test_indexed_forms_accepted_on_run(self, spec):
        # `neml2-run` sets `torch.set_default_device`, so a specific device
        # index is meaningful and accepted.
        from neml2.cli.run import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["input.i", "driver", "--device", spec])
        assert args.device == spec

    def test_rejects_unknown_family(self, capsys):
        from neml2.cli.run import _build_parser

        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["input.i", "driver", "--device", "foo"])
        # argparse catches the ValueError from `_device_arg` and formats its
        # own "invalid <type> value" line; the underlying validator's message
        # is swallowed. We just verify the invalid-value message reaches the
        # user (either stream is fine).
        captured = capsys.readouterr()
        assert "invalid _device_arg value: 'foo'" in (captured.out + captured.err)


class TestAotiShimDeviceValidation:
    def test_rejects_unknown_family(self, tmp_path):
        # A minimum valid artifact_root: contains a metadata.json so the shim
        # gets past the FileNotFoundError guard and reaches the device check.
        (tmp_path / "metadata.json").write_text('{"schema_version": 14}')
        from neml2.aoti._shim import AOTIModel

        with pytest.raises(ValueError, match="unknown device family"):
            AOTIModel(tmp_path, device="foo")


class TestAcceleratorJobsWarning:
    """The `_j > 1 with an accelerator target` warning printed by neml2-compile.

    Extracted from `main()` as `_accelerator_jobs_warning` so the branch is
    unit-testable without spinning up a real compile pool.
    """

    def test_returns_none_for_serial(self):
        from neml2.cli.aoti_compile import _accelerator_jobs_warning

        assert _accelerator_jobs_warning(1, ["cpu", "cuda"]) is None

    def test_returns_none_for_cpu_only_parallel(self):
        from neml2.cli.aoti_compile import _accelerator_jobs_warning

        # Multiple workers on CPU alone is fine -- the warning is only about
        # accelerator contexts + codegen compilers.
        assert _accelerator_jobs_warning(4, ["cpu"]) is None

    def test_warns_for_parallel_cuda(self):
        from neml2.cli.aoti_compile import _accelerator_jobs_warning

        msg = _accelerator_jobs_warning(4, ["cpu", "cuda"])
        assert msg is not None
        assert "-j4" in msg
        assert "cuda" in msg

    def test_warns_for_parallel_multi_accelerator(self):
        from neml2.cli.aoti_compile import _accelerator_jobs_warning

        msg = _accelerator_jobs_warning(2, ["cpu", "cuda", "xpu"])
        assert msg is not None
        # Families listed sorted, cpu omitted.
        assert "cuda, xpu" in msg


class TestDeviceDtypeCompatCli:
    """`--device` x `--dtype` compatibility gate: `mps + float64` is the only
    hard-invalid combination today. `neml2-compile` warns on each dropped
    combination and errors when nothing valid remains; `neml2-run` (single
    device) errors straight out.
    """

    _INPUT = Path(__file__).resolve().parents[2] / "tests" / "aoti" / "forward_single" / "model.i"

    def test_compile_errors_when_all_invalid(self, tmp_path, capsys):
        from neml2.cli.aoti_compile import main

        # argparse's parser.error() calls sys.exit(2) -> SystemExit; catch it
        # rather than expect a normal return, matching the CLI-error convention.
        with pytest.raises(SystemExit) as excinfo:
            main(
                [
                    str(self._INPUT),
                    "--model",
                    "model",
                    "--device",
                    "mps",
                    "--dtype",
                    "float64",
                    "--output-dir",
                    str(tmp_path),
                ]
            )
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "no supported (device, dtype) combinations" in err

    def test_compile_warns_and_drops_partial_invalid(self, tmp_path, capsys, monkeypatch):
        # Stub the actual compile so we only exercise the warn+drop path.
        # `export_model_multidevice` is called with the filtered devices as
        # its 4th positional arg and dtype as a keyword; the stub captures
        # both and returns a minimum metadata shape main() consumes.
        from neml2.cli import aoti_compile as compile_mod

        recorded: dict = {}

        def _stub_export(*args, **kwargs):
            recorded["devices"] = args[3]
            recorded["dtype"] = kwargs.get("dtype")
            return {
                "schema_version": 14,
                "type": "composed",
                "inputs": [],
                "outputs": [],
                "derivatives": [],
                "parameter_derivatives": [],
            }

        monkeypatch.setattr(compile_mod, "export_model_multidevice", _stub_export)

        rc = compile_mod.main(
            [
                str(self._INPUT),
                "--model",
                "model",
                "--device",
                "cpu",
                "mps",
                "--dtype",
                "float64",
                "--output-dir",
                str(tmp_path),
                "--no-stub",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 0
        assert "ignoring mps + float64" in err.lower()
        # The valid combination survived; the invalid one was dropped.
        assert recorded["devices"] == ["cpu"]
        assert recorded["dtype"] == "float64"

    def test_run_errors_on_invalid_combination(self, capsys):
        from neml2.cli.run import main

        with pytest.raises(SystemExit) as excinfo:
            main([str(self._INPUT), "driver", "--device", "mps", "--dtype", "float64"])
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "unsupported (device, dtype) combination" in err
        assert "mps" in err
        assert "float64" in err
