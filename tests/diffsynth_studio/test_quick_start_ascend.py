"""Quick-start test: doc under test is ``sources/diffsynth_studio/quick_start.md``.

Run: ``python -m unittest tests.diffsynth_studio.test_quick_start_ascend -v 2>&1``

Env (injected by the engine ``quick-start-template.yml``, triggered by
``diffsynth_studio-quick-start.yml``): ``MONITORED_DOC_URL``, ``UPSTREAM_REF``,
``NPU_READY=true`` (otherwise the class is skipped).
"""

from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path

from doc_test.base import MarkdownDocTestBase
from doc_test.model_cache import (
    ensure_safetensors,
    purge_huggingface_corrupt,
    report_huggingface_state,
    resolve_huggingface_cache,
)


def _is_truthy(value: str | None) -> bool:
    """``'true'`` -> True (case-insensitive); anything else (including unset) -> False."""
    if not value:
        return False
    return value.strip().lower() == 'true'


def _e2e_enabled() -> bool:
    """Return True when ``NPU_READY=true`` is set, releasing the skip."""
    return _is_truthy(os.environ.get('NPU_READY'))


class TestQuickStartAscend(MarkdownDocTestBase, unittest.TestCase):
    """End-to-end test: fetch doc -> validate contract -> run ``#test-setup``
    / ``#test`` in order -> compare against ``#test-result``."""

    # Cold Hugging Face snapshot of SD 1.5 plus five inference steps.
    DEFAULT_COMMAND_TIMEOUT = 7200
    USER_AGENT = 'ascend-docs/quick-start'
    ERROR_MARKERS = (
        *MarkdownDocTestBase.ERROR_MARKERS,
        'applicaiton exception',  # typo in CANN's Python driver (sic)
        'ERR99999',  # CANN sentinel for unrecoverable runtime failure
    )

    _MODEL_ID = 'stable-diffusion-v1-5/stable-diffusion-v1-5'
    _CANN_SET_ENV = '/usr/local/Ascend/ascend-toolkit/set_env.sh'

    # DiffSynth resolves ``ModelConfig(model_id=..., origin_file_pattern=...)``
    # against ``<DIFFSYNTH_MODEL_BASE_PATH or ./models>/<model_id>/``, and its
    # ``download()`` passes the files already sitting there as
    # ``ignore_patterns``. So priming that tree on A3 makes the doc's own
    # snapshot_download skip the weights.
    _MODELSCOPE_BASE = (
        'https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5'
        '/resolve/master'
    )
    _MODEL_FILES = (
        'text_encoder/model.safetensors',
        'unet/diffusion_pytorch_model.safetensors',
        'vae/diffusion_pytorch_model.safetensors',
        'tokenizer/merges.txt',
        'tokenizer/special_tokens_map.json',
        'tokenizer/tokenizer_config.json',
        'tokenizer/vocab.json',
    )

    @classmethod
    def _prime_model_from_modelscope(cls) -> None:
        """Fetch the SD 1.5 weights from ModelScope into the doc's model dir.

        The A3 pool reaches Hugging Face only through hf-mirror, whose shared
        account is over its egress quota: run 48539906184 spent 13.5 min on
        one file and then got HTTP 429 on the repo API, and run 48572081248
        spent 1 h 25 min on the unet alone and blew the 2 h per-command
        timeout. ModelScope hosts the same bytes at the same relative paths,
        so the doc's pipeline loads them from disk instead.

        ``DIFFSYNTH_SKIP_DOWNLOAD`` is set for the same reason: with every
        file already present, DiffSynth would still call the hf-mirror repo
        API before skipping the download, and that call is what got rate
        limited. The A2 leg keeps the document's own Hugging Face path.
        """
        model_dir = Path.cwd() / 'models' / cls._MODEL_ID
        for relative in cls._MODEL_FILES:
            target = model_dir / relative
            if target.is_file() and target.stat().st_size > 0:
                print(f'setup: model file already present {target}')
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(f'{target.name}.part')
            print(f'setup: seeding {target} from ModelScope')
            try:
                subprocess.run(
                    [
                        'curl', '-fL', '--retry', '3', '--retry-delay', '5',
                        '--connect-timeout', '30', '--max-time', '1800',
                        '-o', str(partial),
                        f'{cls._MODELSCOPE_BASE}/{relative}',
                    ],
                    check=True,
                )
                partial.replace(target)
            finally:
                partial.unlink(missing_ok=True)
            print(f'setup: seeded {target} ({target.stat().st_size}B)')
        os.environ['DIFFSYNTH_SKIP_DOWNLOAD'] = 'True'

    @classmethod
    def prepare_environment(cls) -> None:
        """Source CANN env once so later ``bash -c`` blocks inherit it.

        Class-level setup: run once per test class, triggered by
        ``setUpClass``. Each labeled fence is a new subprocess, so a
        ``source set_env.sh`` block in the document does not persist.

        Merge is overwrite, not ``setdefault``: the container image may
        already ship ``LD_LIBRARY_PATH``, which would otherwise hide the
        CANN increment from ``set_env.sh``.
        """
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

        path_dirs = '/usr/local/sbin:/usr/local/bin'
        current_path = os.environ.get('PATH', '')
        if path_dirs not in current_path:
            os.environ['PATH'] = f'{path_dirs}:{current_path}'

        # A3 runners reach Hugging Face only through the mirror (direct
        # access returns 503); A2 dials huggingface.co directly. The doc
        # pulls stable-diffusion-v1-5 through the HF hub. Xet off on A3:
        # its data plane lives on cas-bridge.xethub.hf.co, outside
        # HF_ENDPOINT. The A3 pool runner exposes two cards while the doc
        # runs the pipeline on npu:0, so keep one visible card there.
        if os.environ.get('MACHINE_TYPE') == 'a3':
            os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
            os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
            os.environ.setdefault('ASCEND_RT_VISIBLE_DEVICES', '0')
            cls._prime_model_from_modelscope()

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

    @unittest.skipIf(
        not _e2e_enabled(),
        'end-to-end requires NPU runner; set NPU_READY=true',
    )
    def test_runs_doc(self) -> None:
        """Run the full pre_process -> parse -> execute -> post_process flow."""

        self.run_template()


if __name__ == '__main__':
    unittest.main()
