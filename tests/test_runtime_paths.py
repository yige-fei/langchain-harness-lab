import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import Mock, patch

import runtime_paths as paths
import supervisor_5b as sv


class LayoutTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        parent = Path(tmp.name).resolve() / "Tool Box"
        lab = parent / "langchain-harness-lab"
        lab.mkdir(parents=True)
        source = lab / "runtime_paths.py"
        source.write_bytes(Path(paths.__file__).read_bytes())
        self.check = runpy.run_path(str(source))["validate_installation"]
        self.cfg = self.check.__globals__
        self.target = parent / "mock-python"
        self.target.touch(mode=0o700)
        self.cfg["FRAMEWORK_PYTHON"] = self.target
        for name in ("PYTHON", "SAMTOOLKIT_PYTHON"):
            python = self.cfg[name]
            python.parent.mkdir(parents=True)
            python.symlink_to(self.target)
        for script in ("supervisor_5b.py", "agent_5b.py", "agent_probe_5c.py", "search_lab/wiki_worker.py"):
            (lab / script).parent.mkdir(exist_ok=True)
            (lab / script).touch()
        self.cfg["SAMTOOLKIT_SERVER"].touch()
        (lab / "results").mkdir()
        self.workspace = parent / "sam-toolkit-mcp/examples"
        self.workspace.mkdir()

    def test_valid_with_spaces(self):
        self.check()
        self.assertEqual(self.cfg["WORKSPACE"], self.workspace)
        self.assertEqual(paths.literal(self.workspace), f'"{self.workspace}"')
        self.assertEqual(sv.WORKSPACE_LABEL, str(paths.WORKSPACE))
        self.assertEqual(set(sv.AGENT_ENV), {"PATH", "HOME", "LANG"})
        self.assertIn('(deny network-outbound (remote unix-socket))', sv.AGENT_PROFILE_5C)
        self.assertIn('(deny file-write*)', sv.SEARCH_PROFILE_5C)
        self.assertIn('(deny process-exec)', sv.AGENT_PROFILE_5C)

    def test_unsafe_literals(self):
        for value in ('/bad"', '/bad\\', '/bad\n', '/bad\x00', '/bad\t', '/x/../y', 'relative'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                paths.literal(Path(value))

    def test_missing_and_symlink_workspace(self):
        self.workspace.rmdir()
        with self.assertRaises(FileNotFoundError):
            self.check()
        self.workspace.symlink_to(self.target.parent)
        with self.assertRaises(ValueError):
            self.check()

    def test_reject_log_alias(self):
        self.cfg["AGENT_RUN_LOG"].symlink_to(self.target)
        with self.assertRaises(ValueError):
            self.check()

    def test_wrong_interpreter(self):
        for name in ("PYTHON", "SAMTOOLKIT_PYTHON"):
            python = self.cfg[name]
            python.unlink()
            python.touch(mode=0o700)
            with self.assertRaises(ValueError):
                self.check()
            python.unlink()
            python.symlink_to(self.target)


class CleanupTests(unittest.TestCase):
    def test_reaped_root_never_signalled(self):
        probe = Mock(pid=501, returncode=0)
        with patch.object(sv, "kill_tree") as kill:
            sv.cleanup_probe(probe, None)
            kill.assert_not_called()
            probe.wait.assert_called_once()

    def test_unreaped_timeout_preserves_cleanup(self):
        probe = Mock(pid=501, returncode=None)
        monitor = Mock()
        monitor.stop.return_value = {502: "a"}
        with patch.object(sv, "kill_tree") as kill:
            sv.cleanup_probe(probe, monitor)
            kill.assert_called_once_with({501}, {502: "a"})
            probe.wait.assert_called_once()

    def test_reused_root_and_descendant(self):
        monitor = sv.ProbeMonitor(501, interval=0)
        monitor.identity = "first"
        with patch.object(sv, "process_tree", side_effect=[
                {501: "first", 502: "old", 503: "same"}, {501: "new", 504: "other"}]):
            monitor._loop()
        self.assertEqual(monitor.seen, {502: "old", 503: "same"})
        table = [(501, 1, 501, "new"), (502, 1, 502, "new"), (503, 1, 503, "same")]
        with patch.object(sv, "_process_table", return_value=table), patch.object(os, "kill") as kill, \
                patch.object(os, "killpg") as group:
            sv.cleanup_probe(Mock(pid=501, returncode=0), monitor)
            self.assertEqual([call.args[0] for call in kill.call_args_list], [503, 503])
            group.assert_not_called()


class BoundaryTests(unittest.TestCase):
    def test_mcp_transport_uses_fixed_sibling_only(self):
        import sys
        import warnings
        transport = Mock()
        libs = {"langchain_core._api": Mock(LangChainBetaWarning=UserWarning),
                "fastmcp.client.transports": Mock(StdioTransport=transport),
                "langchain_ollama": Mock()}
        with patch.dict(sys.modules, libs), patch.dict(os.environ, sv.AGENT_ENV, clear=True), warnings.catch_warnings():
            config = runpy.run_path(str(paths.LAB / "harness_config.py"))
            config["make_mcp_transport"]()
        sibling = paths.LAB.parent / "sam-toolkit-mcp"
        transport.assert_called_once_with(command=str(sibling / ".venv/bin/python"),
                                          args=[str(sibling / "server.py")],
                                          env={"SAM_TOOLKIT_WORKSPACE": sv.WORKSPACE_LABEL},
                                          cwd=str(sibling), keep_alive=False)
        self.assertEqual(sv.WORKSPACE_LABEL, str(sibling / "examples"))
        self.assertEqual(config["ALLOWED_TOOLS"], {"inspect_python", "inspect_csv"})
        self.assertEqual(config["OLLAMA_BASE_URL"], "http://127.0.0.1:11434")

    def test_status_success_and_timeout(self):
        import sys
        from contextlib import ExitStack
        for timed_out in (False, True):
            with self.subTest(timeout=timed_out), ExitStack() as stack:
                probe = Mock(pid=501, returncode=None if timed_out else 0)
                if timed_out:
                    probe.communicate.side_effect = sv.subprocess.TimeoutExpired("synthetic", 1)
                else:
                    probe.communicate.return_value = ('{"ok":true}', None)
                stack.enter_context(patch.dict(sys.modules, {"resource_guard": Mock(free_gib=lambda: 20)}))
                stack.enter_context(patch.object(sv.wc, "load_user_agent", side_effect=ValueError))
                spawn = stack.enter_context(patch.object(sv.subprocess, "Popen", return_value=probe))
                monitor = stack.enter_context(patch.object(sv, "ProbeMonitor"))
                monitor.return_value.start.return_value.stop.return_value = {502: "start"}
                kill = stack.enter_context(patch.object(sv, "kill_tree"))
                report = sv.status_report()
                self.assertEqual(report["agent_probe"]["ok"], not timed_out)
                self.assertEqual(spawn.call_args.kwargs["env"], sv.AGENT_ENV)
                self.assertEqual(spawn.call_args.args[0][-2:], [str(paths.PYTHON), str(paths.LAB / "agent_probe_5c.py")])
                kill.assert_called_once_with({501} if timed_out else set(), {502: "start"})
