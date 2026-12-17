"""Guard sources/roll/quick_start.md on an NPU runner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from typing import ClassVar

from doc_test.base import MarkdownDocTestBase
from doc_test.model_cache import (
    ensure_safetensors,
    purge_modelscope_corrupt,
    resolve_modelscope_cache,
)


def _is_truthy(value: str | None) -> bool:
    if not value:
        return False
    return value.strip().lower() == 'true'


def _e2e_enabled() -> bool:
    return _is_truthy(os.environ.get('NPU_READY'))


def _check_roll_releases() -> None:
    # The shared monitor also returns plain tags and commits as UPSTREAM_REF.
    token = os.environ.get('GH_TOKEN')
    output = subprocess.check_output(
        [
            'curl', '-fsS', '--retry', '3', '--max-time', '30', '-H', '@-',
            'https://api.github.com/repos/alibaba/ROLL/releases?per_page=1',
        ],
        input=f'Authorization: Bearer {token}\n' if token else '',
        text=True,
    )
    releases = json.loads(output)
    if not isinstance(releases, list):
        raise RuntimeError('Unexpected response from the ROLL releases API')
    if releases:
        raise AssertionError(
            f"ROLL published release {releases[0]['tag_name']}. "
            "Update sources/roll/quick_start.md and its test to use the "
            "published release before running the quick start."
        )


class TestQuickStartAscend(MarkdownDocTestBase, unittest.TestCase):
    DEFAULT_COMMAND_TIMEOUT = 1800
    USER_AGENT = 'cosdt-ci-test/quick-start'
    # Stop at the first failed command in a document shell block.
    _LANG_RUNNER: ClassVar[dict[str, tuple[str, ...]]] = {
        **MarkdownDocTestBase._LANG_RUNNER,
        'shell': ('bash', '-ec'),
    }
    ERROR_MARKERS = (
        *MarkdownDocTestBase.ERROR_MARKERS,
        'applicaiton exception',
        'ERR99999',
    )

    _CANN_SET_ENV = '/usr/local/Ascend/ascend-toolkit/set_env.sh'
    _FLA_PACKAGES = {
        'a2': 'flash-linear-attention-npu-a2',
        'a3': 'flash-linear-attention-npu-a3',
    }
    _FLA_DOC_PACKAGE = 'flash-linear-attention-npu-a2'
    _TRAINING_CONFIGS = {
        'examples/agentic_demo/run_agentic_pipeline_frozen_lake_single_node_demo.sh':
            'examples/agentic_demo/agent_val_frozen_lake_single_node_demo.yaml',
        '--config_name agentic_val_sokoban':
            'examples/qwen2.5-0.5B-agentic/agentic_val_sokoban.yaml',
    }

    def run_command(self, cmd, env, cwd, timeout, language='shell'):
        if language == 'shell' and '-e ./vllm-ascend' in cmd:
            # Cloning submodules and compiling Ascend operators can exceed 30 minutes.
            timeout = max(timeout, 3600)
        if language == 'shell' and self._FLA_DOC_PACKAGE in cmd:
            # The document targets A2. CI also runs A3, which needs the
            # hardware-specific operator package from the same mirror.
            machine = os.environ.get('MACHINE_TYPE', '').strip().lower()
            package = self._FLA_PACKAGES.get(machine)
            if package is None:
                raise RuntimeError(
                    'MACHINE_TYPE must be a2 or a3 to select the '
                    'flash-linear-attention-npu package'
                )
            cmd = cmd.replace(self._FLA_DOC_PACKAGE, package)
        config = next((path for entry, path in self._TRAINING_CONFIGS.items() if entry in cmd), None)
        if language != 'shell' or config is None:
            return super().run_command(cmd, env, cwd, timeout, language)

        # PyYAML is available after the document installs ROLL. Two steps
        # exercise a second weight sync without running the full training job.
        import yaml

        path = Path(cwd) / 'ROLL' / config
        cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
        cfg['max_steps'] = 2
        if path.name == 'agentic_val_sokoban.yaml':
            # Keep all four validation tasks while reducing Ray workers from 96 to 6.
            cfg['rollout_batch_size'] = 64
            cfg['val_batch_size'] = 64
            cfg['train_env_manager'].update(num_env_groups=8, num_groups_partition=[8])
            cfg['val_env_manager'].update(num_env_groups=64, num_groups_partition=[16] * 4)
            # 8 NPUs x 2 samples per device x 4 accumulation steps = 64 samples.
            cfg['actor_train']['training_args']['gradient_accumulation_steps'] = 4
            self.log('Sokoban CI: rollout_batch_size=64, val_batch_size=64, train/val groups=8/64')
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding='utf-8')
        self.log(f'CI training limit: {config} max_steps=2')

        # Training also includes the initial model download and engine startup.
        timeout = max(timeout, 3600)
        # Filesystem timestamps can lag the wall clock slightly.
        log_cutoff = time.time() - 1
        try:
            rc, out, err = super().run_command(cmd, env, cwd, timeout, language)
        except subprocess.TimeoutExpired as exc:
            self._log_training_failure(
                (exc.stdout or b'').decode('utf-8', errors='replace'),
                (exc.stderr or b'').decode('utf-8', errors='replace'),
                env, log_cutoff,
            )
            raise
        if rc != 0:
            self._log_training_failure(out, err, env, log_cutoff)
        return rc, out, err

    def _log_training_failure(self, out, err, env, log_cutoff):
        for stream, content in (('stdout', out), ('stderr', err)):
            if content:
                self.log(f'ROLL training {stream} (full):\n{content.rstrip()}')

        tmp = Path(env.get('RAY_TMPDIR') or env.get('TMPDIR') or '/tmp')
        log_dir = tmp / 'ray/session_latest/logs'
        found = False
        for path in sorted(log_dir.glob('worker-*.err')):
            try:
                stat = path.stat()
                if stat.st_mtime < log_cutoff or not stat.st_size:
                    continue
                with path.open('rb') as log:
                    head = log.read(4096)
                    log.seek(max(0, stat.st_size - 16384))
                    tail = log.read(16384)
            except OSError as exc:
                self.log(f'Could not read Ray worker log {path.name}: {exc}')
                continue
            if any(marker in head or marker in tail for marker in (
                b'InferWorker', b'EngineCore', b'WorkerProc',
            )):
                found = True
                content = tail.decode('utf-8', errors='replace').rstrip()
                self.log(f'Ray worker stderr ({path.name}, tail):\n{content}')
        if not found:
            self.log(f'No matching Ray worker stderr found under {log_dir}')

    def pre_process(self) -> str:
        doc_path = (
            Path(__file__).resolve().parents[2] / 'sources' / 'roll' / 'quick_start.md'
        )
        if not doc_path.is_file():
            raise RuntimeError(
                f'doc not found in local checkout: {doc_path}'
            )
        return doc_path.read_text(encoding='utf-8')

    @classmethod
    def prepare_environment(cls) -> None:
        """CANN env merge, PYTHONNOUSERSITE, PATH prefix, and
        model-cache sanity. Dependency installs live in the doc itself
        (that is the user path); only CI-side hygiene happens here."""
        os.environ['PYTHONNOUSERSITE'] = '1'

        if not os.path.isfile(cls._CANN_SET_ENV):
            raise RuntimeError(
                f'CANN environment script is missing: {cls._CANN_SET_ENV}'
            )

        merged = subprocess.run(
            ['bash', '-ec', f'source {cls._CANN_SET_ENV} >/dev/null; env'],
            capture_output=True,
            text=True,
            check=True,
        )
        for line in merged.stdout.splitlines():
            if '=' not in line:
                continue
            key, _, value = line.partition('=')
            os.environ[key] = value
        path_dirs = '/usr/local/sbin:/usr/local/bin'
        venv_bin = os.path.dirname(sys.executable)
        os.environ['PATH'] = f'{venv_bin}:{path_dirs}:{os.environ.get("PATH", "")}'
        print('setup: sourced CANN environment')

        project_root = Path(__file__).resolve().parents[2] / 'sources' / 'roll'
        os.chdir(project_root)
        print(f'setup: cwd -> {project_root}')

        ensure_safetensors()
        purge_modelscope_corrupt(resolve_modelscope_cache())

    @classmethod
    def setUpClass(cls) -> None:
        if _e2e_enabled():
            _check_roll_releases()
            cls.prepare_environment()

    @unittest.skipIf(
        not _e2e_enabled(),
        'end-to-end requires NPU runner; set NPU_READY=true',
    )
    def test_runs_doc(self) -> None:
        self.run_template()


if __name__ == '__main__':
    unittest.main()
