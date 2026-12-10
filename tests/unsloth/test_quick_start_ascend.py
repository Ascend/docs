"""Quick-start test: doc under test is ``sources/unsloth/quick_start.md``.
"""

from __future__ import annotations

import os
import subprocess
import unittest

from doc_test.base import MarkdownDocTestBase
from doc_test.model_cache import (
    diagnose_mount_environment,
    ensure_safetensors,
    purge_huggingface_corrupt,
    report_huggingface_state,
    resolve_huggingface_cache,
)


def _is_truthy(value: str | None) -> bool:
    if not value:
        return False
    return value.strip().lower() == 'true'


def _e2e_enabled() -> bool:
    return _is_truthy(os.environ.get('NPU_READY'))


class TestQuickStartAscend(MarkdownDocTestBase, unittest.TestCase):
    DEFAULT_COMMAND_TIMEOUT = 3600
    USER_AGENT = 'ascend-docs/quick-start'
    ERROR_MARKERS = (
        *MarkdownDocTestBase.ERROR_MARKERS,
        'applicaiton exception',
        'ERR99999',
    )

    _MODEL_IDS = (
        'Qwen/Qwen3.5-0.8B',
        'Qwen/Qwen3-0.6B',
    )
    _CANN_SET_ENV = '/usr/local/Ascend/ascend-toolkit/set_env.sh'

    @classmethod
    def _report_index_state(cls) -> None:
        """Print what the A3 pool's pip can see for ``unsloth_zoo``.

        Four A3 runs failed on ``No matching distribution found for
        unsloth_zoo>=2026.12.5`` while the A2 leg installed 2026.12.5 from
        the same mirror minutes apart. This dumps both index pages and pip's
        own view so the next run shows whether the pool is hitting a stale
        edge or pip is dropping an index.
        """
        for url in (
            'https://repo.huaweicloud.com/repository/pypi/simple/unsloth-zoo/',
            'https://pypi.org/simple/unsloth-zoo/',
        ):
            probe = subprocess.run(
                ['bash', '-c', f'curl -s -o /dev/null -w "%{{http_code}}" {url}'],
                capture_output=True, text=True, check=False,
            )
            body = subprocess.run(
                ['bash', '-c', f'curl -s {url}'],
                capture_output=True, text=True, check=False,
            )
            print(
                f'setup: index {url} http={probe.stdout.strip()} '
                f'has_2026.12.5={"2026.12.5" in body.stdout} '
                f'bytes={len(body.stdout)}'
            )
        seen = subprocess.run(
            ['python', '-m', 'pip', 'index', 'versions', 'unsloth_zoo'],
            capture_output=True, text=True, check=False,
        )
        print(f'setup: pip index versions unsloth_zoo rc={seen.returncode}')
        print(seen.stdout.strip()[:2000])
        print(seen.stderr.strip()[:2000])

    @classmethod
    def prepare_environment(cls) -> None:
        path_dirs = '/usr/local/sbin:/usr/local/bin'
        current_path = os.environ.get('PATH', '')
        os.environ['PATH'] = f'{path_dirs}:{current_path}'
        os.environ.setdefault('ASCEND_RT_VISIBLE_DEVICES', '0')

        # A3 runners reach Hugging Face only through the mirror (direct
        # access returns 503); A2 dials huggingface.co directly. The doc
        # pulls Qwen3.5-0.8B and Qwen3-0.6B through the HF hub. Xet off on
        # A3: its data plane lives on cas-bridge.xethub.hf.co, outside
        # HF_ENDPOINT, and the redirected HEAD there carries no
        # Content-Length - snapshot_download refuses any file whose size it
        # cannot read.
        if os.environ.get('MACHINE_TYPE') == 'a3':
            os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
            os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
            cls._report_index_state()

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

        ensure_safetensors()
        for model_id in cls._MODEL_IDS:
            diagnose_mount_environment(model_id=model_id)
            report_huggingface_state(model_id)
        purge_huggingface_corrupt(resolve_huggingface_cache())

    @classmethod
    def setUpClass(cls) -> None:
        if _e2e_enabled():
            cls.prepare_environment()

    @unittest.skipIf(
        not _e2e_enabled(),
        'end-to-end requires NPU runner; set NPU_READY=true',
    )
    def test_runs_doc(self) -> None:
        self.run_template()


if __name__ == '__main__':
    unittest.main()
