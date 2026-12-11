"""Quick-start test: doc under test is ``sources/aibrix/quick_start.md``.

Run: ``python -m unittest tests.aibrix.test_quick_start_ascend -v 2>&1``

Env (injected by the engine ``quick-start-template.yml``, triggered by
``aibrix-quick-start.yml``): ``MONITORED_DOC_URL``, ``UPSTREAM_REF``,
``NPU_READY=true`` (otherwise the class is skipped).
"""

from __future__ import annotations

import os
import shlex
import shutil
import signal
import subprocess
import time
import unittest
from pathlib import Path

from doc_test.base import MarkdownDocTestBase
from doc_test.model_cache import (
    ensure_safetensors,
    purge_huggingface_corrupt,
    report_huggingface_state,
    resolve_huggingface_cache,
)

_WORK_DIR = Path('.aibrix-quick-start')
_CANN_SET_ENV = '/usr/local/Ascend/ascend-toolkit/set_env.sh'
_ATB_SET_ENV = '/usr/local/Ascend/nnal/atb/latest/atb/set_env.sh'


def _is_truthy(value: str | None) -> bool:
    """``'true'`` -> True (case-insensitive); anything else (including unset) -> False."""
    if not value:
        return False
    return value.strip().lower() == 'true'


def _e2e_enabled() -> bool:
    """Return True when ``NPU_READY=true`` is set, releasing the skip."""
    return _is_truthy(os.environ.get('NPU_READY'))


def _read_pids(path: Path) -> list[int]:
    try:
        text = path.read_text(encoding='utf-8')
    except OSError:
        return []
    pids: list[int] = []
    for token in text.split():
        try:
            pid = int(token)
        except ValueError:
            continue
        if pid > 1:
            pids.append(pid)
    return pids


def _stop_pid(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(30):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return


def cleanup_aibrix_workdir(root: Path) -> None:
    for pid in _read_pids(root / 'vllm.pid'):
        _stop_pid(pid)
    local_pids = root / 'aibrix' / 'deployment' / 'local' / '.pids'
    for pid in _read_pids(local_pids):
        _stop_pid(pid)
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)


class TestQuickStartAscend(MarkdownDocTestBase, unittest.TestCase):
    """End-to-end test: fetch doc -> validate contract -> run ``#test-setup``
    / ``#test`` in order -> compare against ``#test-result``."""

    DEFAULT_COMMAND_TIMEOUT = 3600
    USER_AGENT = 'ascend-docs/quick-start'
    ERROR_MARKERS = (
        *MarkdownDocTestBase.ERROR_MARKERS,
        'applicaiton exception',  # typo in CANN's Python driver (sic)
        'ERR99999',
        'Invalid device ID',
        'Address already in use',
        'libatb.so',
        'no healthy upstream',
    )

    _MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'

    @classmethod
    def prepare_environment(cls) -> None:
        """Source CANN / ATB once so later ``bash -c`` blocks inherit them.

        Class-level setup: run once per test class, triggered by
        ``setUpClass``. Each labeled fence is a new subprocess, so a
        ``source set_env.sh`` block in the document does not persist.

        Merge is overwrite, not ``setdefault``: the container image may
        already ship ``LD_LIBRARY_PATH``, which would otherwise hide the
        CANN increment from ``set_env.sh``.
        """
        venv_prefix = ''
        virtual_env = os.environ.get('VIRTUAL_ENV')
        if virtual_env:
            venv_prefix = str(Path(virtual_env) / 'bin')

        missing = [p for p in (_CANN_SET_ENV, _ATB_SET_ENV) if not os.path.isfile(p)]
        if missing:
            raise RuntimeError(
                'required Ascend env scripts missing: ' + ', '.join(missing)
            )
        sourced = ' && '.join(
            f'source {shlex.quote(script)} >/dev/null 2>&1'
            for script in (_CANN_SET_ENV, _ATB_SET_ENV)
        )
        merged = subprocess.run(
            ['bash', '-c', f'{sourced}; env'],
            capture_output=True,
            text=True,
            check=True,
        )
        for line in merged.stdout.splitlines():
            if '=' not in line:
                continue
            key, _, value = line.partition('=')
            os.environ[key] = value
        extras = []
        for extra in ('/usr/local/sbin', '/usr/local/bin', '/usr/sbin'):
            parts = os.environ.get('PATH', '').split(':')
            if extra not in parts:
                extras.append(extra)
        if extras:
            os.environ['PATH'] = os.environ.get('PATH', '') + ':' + ':'.join(extras)
        if venv_prefix:
            current = os.environ.get('PATH', '')
            if not current.startswith(venv_prefix + ':'):
                os.environ['PATH'] = f'{venv_prefix}:{current}'
        # The runner gets HTTP 400 from proxy.golang.org for
        # klauspost/compress@v1.17.9. A pipe in GOPROXY retries the next
        # proxy on any error; a comma only retries on 404 or 410.
        os.environ['GOPROXY'] = (
            'https://proxy.golang.org'
            '|https://repo.huaweicloud.com/repository/goproxy'
            '|https://goproxy.cn'
            '|direct'
        )
        print('setup: sourced CANN and ATB env')

        # A3 runners reach Hugging Face only through the mirror (direct
        # access returns 503); A2 dials huggingface.co directly. The doc
        # pulls Qwen2.5-0.5B-Instruct through the HF hub. Xet off on A3:
        # its data plane lives on cas-bridge.xethub.hf.co, outside
        # HF_ENDPOINT, and the redirected HEAD there carries no
        # Content-Length - snapshot_download refuses any file whose size it
        # cannot read. The A3 pool runner exposes two cards while the doc
        # serves one engine on one card, so keep one visible card there.
        if os.environ.get('MACHINE_TYPE') == 'a3':
            os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
            os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
            os.environ.setdefault('ASCEND_RT_VISIBLE_DEVICES', '0')

        ensure_safetensors()
        report_huggingface_state(cls._MODEL_ID)
        purge_huggingface_corrupt(resolve_huggingface_cache())

    @classmethod
    def setUpClass(cls) -> None:
        """Run env setup once per class. ``@unittest.skipIf`` only skips
        the test *method* — ``setUpClass`` itself always runs, so the
        ``if _e2e_enabled()`` guard keeps heavy setup from firing when
        ``NPU_READY`` is unset.
        """
        if _e2e_enabled():
            cls.prepare_environment()

    def run_command(
        self,
        cmd: str,
        env: dict,
        cwd,
        timeout: int,
        language: str = 'shell',
    ) -> tuple[int, str, str]:
        rc, out, err = super().run_command(cmd, env, cwd, timeout, language)
        if rc != 0 and 'vllm.log' in cmd:
            log_path = (Path(cwd) if cwd else Path.cwd()) / _WORK_DIR / 'vllm.log'
            if log_path.is_file():
                content = log_path.read_text(encoding='utf-8', errors='replace')
                if len(content) > 256_000:
                    content = content[-256_000:]
                self.log(f'vllm.log (full, {len(content)}B):\n{content.rstrip()}')
        return rc, out, err

    def post_process(self) -> None:
        cleanup_aibrix_workdir(_WORK_DIR)

    @unittest.skipIf(
        not _e2e_enabled(),
        'end-to-end requires NPU runner; set NPU_READY=true',
    )
    def test_runs_doc(self) -> None:
        """Run the full pre_process -> parse -> execute -> post_process flow."""

        self.run_template()


if __name__ == '__main__':
    unittest.main()
