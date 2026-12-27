import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from visualgendock import hardware


class HardwareTests(unittest.TestCase):
    def test_cpu_and_memory_read_synthetic_linux_resources(self):
        with tempfile.TemporaryDirectory() as workspace:
            cpuinfo = Path(workspace) / "cpuinfo"
            cpuinfo.write_text("processor: 0\nmodel name: Test CPU\n", encoding="utf-8")
            meminfo = Path(workspace) / "meminfo"
            meminfo.write_text("MemTotal: 4096 kB\nMemAvailable: 1024 kB\n", encoding="utf-8")
            self.assertEqual(hardware._cpu_name(cpuinfo), "Test CPU")
            self.assertEqual(
                hardware._memory(meminfo),
                {
                    "ram_total": 4096 * 1024,
                    "ram_available": 1024 * 1024,
                },
            )
            self.assertIsNone(hardware._memory(meminfo.with_name("absent"))["ram_total"])

    def test_cuda_probe_parses_memory_without_shell(self):
        output = "0, NVIDIA Example, 8192, 4096\n1, Unknown GPU, [N/A], [N/A]\n"
        with (
            patch.object(hardware.shutil, "which", return_value="/app/nvidia-smi"),
            patch.object(
                hardware.subprocess, "run", return_value=SimpleNamespace(stdout=output)
            ) as run,
        ):
            devices = hardware._nvidia_devices()

        self.assertEqual(
            devices[0],
            {
                "kind": "cuda",
                "index": 0,
                "name": "NVIDIA Example",
                "vram_total": 8192 * 1024**2,
                "vram_free": 4096 * 1024**2,
                "usable": False,
            },
        )
        self.assertIsNone(devices[1]["vram_free"])
        self.assertEqual(run.call_args.args[0][0], "/app/nvidia-smi")
        self.assertEqual(run.call_args.kwargs["timeout"], 3)
        self.assertFalse(run.call_args.kwargs.get("shell", False))

    def test_failed_driver_probe_degrades_to_no_devices(self):
        with (
            patch.object(hardware.shutil, "which", return_value="/app/nvidia-smi"),
            patch.object(
                hardware.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired("nvidia-smi", 3),
            ),
        ):
            self.assertEqual(hardware._nvidia_devices(), [])

    def test_amd_driver_reports_vram_and_excludes_drm_connectors(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            device = root / "card2" / "device"
            device.mkdir(parents=True)
            (root / "card2-DP-1").mkdir()
            for name, value in {
                "vendor": "0x1002",
                "product_name": "AMD test GPU",
                "mem_info_vram_total": "8192",
                "mem_info_vram_used": "1024",
            }.items():
                (device / name).write_text(value, encoding="utf-8")
            self.assertEqual(
                hardware._amd_devices(root),
                [
                    {
                        "kind": "rocm",
                        "index": 2,
                        "name": "AMD test GPU",
                        "vram_total": 8192,
                        "vram_free": 7168,
                        "usable": False,
                    }
                ],
            )

    def test_rocm_runtime_uses_torch_cuda_namespace(self):
        torch = SimpleNamespace(
            version=SimpleNamespace(hip="6.3"),
            cuda=SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 1,
                get_device_properties=lambda index: SimpleNamespace(
                    name=f"AMD GPU {index}", total_memory=8192
                ),
                mem_get_info=lambda index: (4096, 8192),
            ),
        )
        with patch.object(hardware.importlib, "import_module", return_value=torch):
            kind, devices = hardware._torch_devices()
        self.assertEqual(kind, "rocm")
        self.assertTrue(devices[0]["usable"])
        self.assertEqual(devices[0]["vram_free"], 4096)

    def test_driver_only_devices_do_not_select_unavailable_torch_runtime(self):
        driver_gpu = {"kind": "cuda", "name": "Example", "usable": False}
        with (
            patch.object(hardware, "_torch_devices", return_value=(None, [])),
            patch.object(hardware, "_nvidia_devices", return_value=[driver_gpu]),
            patch.object(hardware, "_amd_devices", return_value=[]),
            patch.object(hardware, "_cpu_name", return_value="Test CPU"),
            patch.object(hardware, "_cpu_threads", return_value=2),
            patch.object(
                hardware,
                "_memory",
                return_value={"ram_total": 8192, "ram_available": 4096},
            ),
            patch.object(hardware.shutil, "which", Mock(return_value="/app/ffmpeg")),
        ):
            report = hardware.detect()
        self.assertEqual(report["recommended_device"], "cpu")
        self.assertEqual(report["devices"], [driver_gpu])
        self.assertTrue(report["ffmpeg"])
