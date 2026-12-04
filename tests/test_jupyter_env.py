"""JupyterHub user environment: kernel, terminal activation, HydroShare
integration, and isolation between the Jupyter server env and the ngen-bmi venv."""
import json
import os
import re
import unittest
from pathlib import Path

from _common import CONDA_JUPYTER, CONDA_PYTHON, KERNEL_DIR, VENV, env_without_venv, run


class TestJupyter(unittest.TestCase):

    def test_jupyter_available(self):
        out = run([str(CONDA_JUPYTER), "--version"])
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("jupyter_server", out.stdout)
        self.assertIn("jupyterlab", out.stdout)

    def test_ngen_bmi_kernel_is_default(self):
        """Ask a running Jupyter server, as JupyterLab does, for its kernels and
        default kernel. ngen-bmi must be the default and be listed exactly once
        (nb_conda_kernels would duplicate a kernelspec placed in a conda env)."""
        spec = json.loads((KERNEL_DIR / "kernel.json").read_text())
        self.assertEqual(spec["display_name"], "Python (ngen-bmi)")
        self.assertTrue(os.access(spec["argv"][0], os.X_OK), spec["argv"][0])
        code = r"""
import json, subprocess, sys, time, urllib.request
srv = subprocess.Popen([sys.argv[1], "server", "--no-browser", "--port", "8899",
                        "--IdentityProvider.token=smoke"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8899/api/kernelspecs?token=smoke") as r:
                print(json.dumps(json.load(r))); break
        except OSError:
            time.sleep(1)
finally:
    srv.terminate(); srv.wait(30)
"""
        out = run([str(CONDA_PYTHON), "-c", code, str(CONDA_JUPYTER)], env=env_without_venv(), timeout=300)
        self.assertTrue(out.stdout.strip(), out.stderr[-2000:])
        specs = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(specs["default"], "ngen-bmi", specs)
        names = [s["spec"]["display_name"] for s in specs["kernelspecs"].values()]
        self.assertEqual(names.count("Python (ngen-bmi)"), 1, names)

    def test_kernel_starts_in_venv(self):
        """Start the kernel through jupyter_client, as JupyterLab does, and ask
        it which Python it is and whether `ngen` sees the same venv."""
        code = r"""
import sys
from jupyter_client.manager import start_new_kernel
km, kc = start_new_kernel(kernel_name="ngen-bmi", startup_timeout=120)
try:
    reply = kc.execute_interactive(
        "import sys, os, shutil, ngen_bmi; print(sys.prefix); print(os.environ['VIRTUAL_ENV']); print(shutil.which('python'))",
        timeout=120, output_hook=lambda m: m["msg_type"] == "stream" and sys.stdout.write(m["content"]["text"]))
    assert reply["content"]["status"] == "ok", reply["content"]
finally:
    kc.stop_channels(); km.shutdown_kernel(now=True)
"""
        out = run([str(CONDA_PYTHON), "-c", code], env=env_without_venv(), timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])
        lines = out.stdout.split()
        self.assertEqual(lines[:2], [str(VENV), str(VENV)], out.stdout)
        self.assertEqual(lines[2], str(VENV / "bin" / "python"), out.stdout)


class TestTerminal(unittest.TestCase):

    def _bash(self, *flags):
        cmd = 'command -v python; python -c "import ngen_bmi, sys; print(sys.prefix)"'
        return run(["bash", *flags, "-c", cmd], env=env_without_venv())

    def test_login_shell_uses_venv(self):
        out = self._bash("-l")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.split(), [str(VENV / "bin" / "python"), str(VENV)], out.stdout)

    def test_interactive_shell_uses_venv(self):
        out = self._bash("-i")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.split()[-2:], [str(VENV / "bin" / "python"), str(VENV)], out.stdout)

    def test_opt_out(self):
        env = env_without_venv()
        env["NGEN_BMI_NO_ACTIVATE"] = "1"
        out = run(["bash", "-l", "-c", "command -v python"], env=env)
        self.assertNotEqual(out.stdout.strip(), str(VENV / "bin" / "python"))


class TestHydroShare(unittest.TestCase):

    def test_packages_in_server_env(self):
        out = run([str(CONDA_PYTHON), "-c", "import nbfetch, hsfiles_jupyter"], env=env_without_venv())
        self.assertEqual(out.returncode, 0, out.stderr)

    def test_nbfetch_extension_enabled(self):
        out = run([str(CONDA_JUPYTER), "server", "extension", "list"], env=env_without_venv())
        text = re.sub(r"\x1b\[[0-9;]*m", "", out.stdout + out.stderr)   # drop ANSI colours
        self.assertRegex(text, r"nbfetch\s+enabled", text)

    def test_server_env_keeps_pydantic2(self):
        """t-route's pydantic<2 stays inside the venv."""
        out = run([str(CONDA_PYTHON), "-c", "import pydantic; print(pydantic.VERSION)"], env=env_without_venv())
        self.assertTrue(out.stdout.strip().startswith("2."), out.stdout + out.stderr)


class TestUserDocs(unittest.TestCase):

    def test_docs_and_examples_shipped(self):
        self.assertTrue(Path("/opt/ngen-bmi/README.md").is_file())
        self.assertTrue(list(Path("/opt/ngen-bmi/examples").glob("*.ipynb")))


if __name__ == "__main__":
    unittest.main()
