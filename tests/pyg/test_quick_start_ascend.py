"""Quick-start-Ascend test: doc under test is ``sources/pyg/quick_start.md``.
"""

from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path

from doc_test.base import MarkdownDocTestBase


def _is_truthy(value: str | None) -> bool:
    if not value:
        return False
    return value.strip().lower() == 'true'


def _e2e_enabled() -> bool:
    return _is_truthy(os.environ.get('NPU_READY'))


class TestQuickStartAscend(MarkdownDocTestBase, unittest.TestCase):
    DEFAULT_COMMAND_TIMEOUT = 1800
    USER_AGENT = 'ascend-docs/quick-start'
    ERROR_MARKERS = (
        *MarkdownDocTestBase.ERROR_MARKERS,
        'applicaiton exception',  # typo in CANN's Python driver (sic)
        'ERR99999',  # CANN sentinel for unrecoverable runtime failure
    )

    _CANN_SET_ENV = '/usr/local/Ascend/ascend-toolkit/set_env.sh'

    # The doc trains on ``Planetoid(root='/root/pyg-qs/data', name='Cora')``,
    # whose raw files live in ``<root>/Cora/raw``.
    _CORA_RAW_DIR = Path('/root/pyg-qs/data/Cora/raw')
    # Same bytes as PyG's own ``url`` (github.com/kimiyoung/planetoid/raw/...),
    # served from the host the A3 pool can actually reach.
    _PLANETOID_BASE = (
        'https://raw.githubusercontent.com/kimiyoung/planetoid/master/data'
    )
    _CORA_FILES = (
        'ind.cora.x',
        'ind.cora.tx',
        'ind.cora.allx',
        'ind.cora.y',
        'ind.cora.ty',
        'ind.cora.ally',
        'ind.cora.graph',
        'ind.cora.test.index',
    )

    @classmethod
    def _prime_cora_cache(cls) -> None:
        """Place the Cora raw files in the doc's dataset dir on A3.

        PyG fetches them through fsspec's HTTP filesystem, which never
        reads the runner's proxy settings, so the request to github.com
        times out on the A3 pool. raw.githubusercontent.com is reachable and
        serves the same bytes; with every raw file already in ``raw_dir``
        the doc's ``Planetoid(...)`` call skips ``download()`` and goes
        straight to ``process()``.
        """
        cls._CORA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        for name in cls._CORA_FILES:
            target = cls._CORA_RAW_DIR / name
            if target.is_file() and target.stat().st_size > 0:
                print(f'setup: cora raw file already present {target}')
                continue
            # Download to a .part sibling and rename only on success: the
            # skip check above accepts any non-empty file, so a curl that
            # dies mid-transfer would otherwise leave a truncated blob that
            # every later A3 run treats as already primed.
            partial = target.with_name(f'{target.name}.part')
            try:
                subprocess.run(
                    [
                        'curl', '-fsSL', '--retry', '3', '--max-time', '120',
                        '-o', str(partial),
                        f'{cls._PLANETOID_BASE}/{name}',
                    ],
                    check=True,
                )
                partial.replace(target)
            finally:
                partial.unlink(missing_ok=True)
            print(f'setup: primed {target} ({target.stat().st_size}B)')

    @classmethod
    def prepare_environment(cls) -> None:
        path_dirs = '/usr/local/sbin:/usr/local/bin'
        current_path = os.environ.get('PATH', '')
        os.environ['PATH'] = f'{path_dirs}:{current_path}'
        os.environ.setdefault('ASCEND_RT_VISIBLE_DEVICES', '0')

        if os.environ.get('MACHINE_TYPE') == 'a3':
            cls._prime_cora_cache()

        if os.path.isfile(cls._CANN_SET_ENV):
            merged = subprocess.run(
                ['bash', '-c', f'source {cls._CANN_SET_ENV} >/dev/null 2>&1; env'],
                capture_output=True, text=True, check=True,
            )
            for line in merged.stdout.splitlines():
                if '=' not in line:
                    continue
                key, _, value = line.partition('=')
                os.environ[key] = value
            print('setup: sourced CANN env from set_env.sh')
        else:
            print(
                f'setup: skipping CANN env source ({cls._CANN_SET_ENV} not present)'
            )

    @classmethod
    def setUpClass(cls) -> None:
        """Run env setup once per class. ``@unittest.skipIf`` only skips
        the test *method* — ``setUpClass`` itself always runs, so the
        ``if _e2e_enabled()`` guard keeps heavy setup from firing on
        non-NPU runners.
        """
        if _e2e_enabled():
            cls.prepare_environment()

    @unittest.skipIf(
        not _e2e_enabled(),
        'end-to-end requires NPU runner; set NPU_READY=true',
    )
    def test_runs_doc(self) -> None:
        """Run the full pre_process -> parse -> execute -> post_process flow."""

        self.run_template()


if __name__ == '__main__':
    unittest.main()
