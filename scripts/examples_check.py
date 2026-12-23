#!/usr/bin/env python3
"""Check upstream examples against examples_manifest.yaml."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath

import yaml

API_BASE = 'https://api.github.com'
TEMPLATE_USES = 'examples-template.yml'
LEGACY_DIRECTORY_UNITS = ('directories', 'mixed')
FETCH_RETRY_WAIT_SECONDS = 10
INTER_PROJECT_PAUSE_SECONDS = 0.5
HTTP_TIMEOUT_SECONDS = 60
CLONE_TIMEOUT_SECONDS = 300
ANNOTATION_LIMIT = 20


class FatalError(Exception):
    """Usage / registry level failure -> exit 2."""


class ConfigError(Exception):
    """Manifest or workflow data problem for one project -> error(config)."""


class FetchError(Exception):
    """Upstream fetch failed after retry -> error(fetch-failed)."""


class ScanRootMissing(Exception):
    """Declared scan root absent upstream -> error(scan-root-missing)."""


class ScanPathMissing(Exception):
    """Explicit scan file absent upstream -> error(scan-path-missing)."""


# ---------------------------------------------------------------------------
# thin workflow read model
# ---------------------------------------------------------------------------

def load_thin_workflows(workflows_dir: Path) -> dict[str, dict]:
    """Map with.project -> engine inputs for every workflow calling the template."""
    projects: dict[str, dict] = {}
    for wf in sorted(workflows_dir.glob('*.yml')):
        if wf.name == 'examples-template.yml':
            continue
        try:
            data = yaml.safe_load(wf.read_text(encoding='utf-8')) or {}
        except yaml.YAMLError as exc:
            raise FatalError(f'{wf.name}: unparseable YAML: {exc}') from exc
        for job in (data.get('jobs') or {}).values():
            uses = (job or {}).get('uses') or ''
            if TEMPLATE_USES not in str(uses):
                continue
            with_inputs = job.get('with') or {}
            name = with_inputs.get('project')
            if not name or not isinstance(name, str):
                raise FatalError(
                    f'{wf.name}: calls {TEMPLATE_USES} without with.project')
            if name in projects:
                raise FatalError(f'{wf.name}: duplicate with.project {name!r}')
            projects[name] = {
                'workflow': wf.name,
                'upstream_repo': with_inputs.get('upstream_repo'),
                'examples_repo': with_inputs.get('examples_repo') or '',
                'default_branch': with_inputs.get('default_branch') or 'main',
            }
    return projects


# ---------------------------------------------------------------------------
# manifest loading and scan config (§2.6 spec)
# ---------------------------------------------------------------------------

def _normalize_extensions(value) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigError('include_extensions must be a non-empty list')
    exts = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError('include_extensions items must be non-empty strings')
        ext = item.strip()
        exts.append(ext if ext.startswith('.') else f'.{ext}')
    return tuple(exts)


def _norm_entry(value: str) -> str:
    return value.rstrip('/') or value


def _find_duplicates(items: list[str]) -> list[str]:
    seen: set[str] = set()
    dups: list[str] = []
    for item in items:
        norm = _norm_entry(item)
        if norm in seen and norm not in dups:
            dups.append(norm)
        seen.add(norm)
    return dups


def _validate_exclude(value) -> list[str]:
    exclude = value or []
    if not isinstance(exclude, list) or not all(
            isinstance(item, str) for item in exclude):
        raise ConfigError('scan.exclude must be a list of strings')
    dups = _find_duplicates(exclude)
    if dups:
        raise ConfigError(f"duplicate paths in scan.exclude: {', '.join(dups)}")
    return exclude


def _validate_paths(paths) -> list[str]:
    if not isinstance(paths, list):
        raise ConfigError('scan.paths must be a list of file paths')
    for value in paths:
        if not isinstance(value, str) or not value.strip():
            raise ConfigError('scan.paths entries must be non-empty strings')
        path = PurePosixPath(value)
        if (not path.parts or path.is_absolute() or '..' in path.parts
                or path.as_posix() != value or '\\' in value or PureWindowsPath(value).drive):
            raise ConfigError(f'scan.paths requires a repository-relative file path: {value!r}')
    dups = _find_duplicates(paths)
    if dups:
        raise ConfigError(f"duplicate paths in scan.paths: {', '.join(dups)}")
    return paths


def _normalize_roots(value) -> tuple[str, ...]:
    if isinstance(value, str):
        raw = [value]
    elif isinstance(value, list) and value:
        raw = value
    else:
        raise ConfigError('scan.root must be a string or a non-empty list of strings')

    roots: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ConfigError('scan.root entries must be strings')
        if item == '':
            roots.append('')
            continue
        if not item.strip() or '\\' in item or PureWindowsPath(item).drive:
            raise ConfigError(
                f'scan.root requires a repository-relative directory path: {item!r}')
        raw_path = PurePosixPath(item)
        if raw_path.is_absolute() or '..' in raw_path.parts:
            raise ConfigError(
                f'scan.root requires a repository-relative directory path: {item!r}')
        norm = raw_path.as_posix()
        roots.append('' if norm == '.' else norm)
    return tuple(dict.fromkeys(roots))


def build_scan_config(scan: dict) -> dict:
    """Translate the scan section; raises ConfigError when invalid or retired."""
    if not isinstance(scan, dict):
        raise ConfigError('scan must be a mapping')
    has_root = 'root' in scan
    unit = scan.get('unit') or 'files'
    if unit in LEGACY_DIRECTORY_UNITS:
        raise ConfigError(
            f'scan.unit={unit} retired. Use scan.include_extensions.')
    if unit != 'files':
        raise ConfigError(
            'scan.unit only supports files. Use scan.include_extensions.')
    paths = _validate_paths(scan.get('paths', []))
    exclude = _validate_exclude(scan.get('exclude'))
    if not has_root:
        return {
            'roots': (),
            'include_extensions': (),
            'paths': paths,
            'exclude': exclude,
        }
    roots = _normalize_roots(scan['root'])
    extensions = _normalize_extensions(scan.get('include_extensions'))
    return {
        'roots': roots,
        'include_extensions': extensions,
        'paths': paths,
        'exclude': exclude,
    }


def load_manifest(path: Path) -> dict:
    """Load one manifest; ConfigError on any data problem (§3.3 row 1)."""
    try:
        data = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f'unparseable YAML: {exc}') from exc
    if not isinstance(data, dict):
        raise ConfigError('manifest must be a mapping')
    supported = data.get('supported') or []
    if not isinstance(supported, list):
        raise ConfigError('supported must be a list')
    seen_supported: set[str] = set()
    self_examples_count = 0
    sup_upstream_paths: list[str] = []
    recorded: list[str] = []
    for entry in supported:
        if not isinstance(entry, dict):
            raise ConfigError('supported entries must be mappings')
        fingerprint = json.dumps(entry, sort_keys=True, ensure_ascii=False, default=str)
        if fingerprint in seen_supported:
            continue
        seen_supported.add(fingerprint)
        if entry.get('source', 'upstream') == 'project':
            self_examples_count += 1
            continue
        path_value = entry.get('path')
        if not isinstance(path_value, str) or not path_value.strip():
            raise ConfigError('supported entries must carry a path')
        sup_upstream_paths.append(path_value)
        recorded.append(path_value)
    unsupported = data.get('unsupported') or []
    if not isinstance(unsupported, list) or not all(
            isinstance(item, str) for item in unsupported):
        raise ConfigError('unsupported must be a list of strings')
    unsup_dups = _find_duplicates(unsupported)
    if unsup_dups:
        raise ConfigError(f"duplicate paths in unsupported: {', '.join(unsup_dups)}")
    recorded.extend(unsupported)
    unique_recorded = list(dict.fromkeys(recorded))
    raw_scan = data.get('scan')
    if raw_scan is None:
        scan = {}
    elif isinstance(raw_scan, dict):
        scan = raw_scan
    else:
        raise ConfigError('scan must be a mapping')
    config = build_scan_config(scan)
    sup_norms = {_norm_entry(p) for p in sup_upstream_paths}
    unsup_norms = {_norm_entry(u) for u in unsupported}
    excl_norms = {_norm_entry(e) for e in config['exclude']}
    paths_norms = {_norm_entry(p) for p in config['paths']}
    for label, overlap in (
        ('supported and unsupported', sorted(sup_norms & unsup_norms)),
        ('supported and scan.exclude', sorted(sup_norms & excl_norms)),
        ('unsupported and scan.exclude', sorted(unsup_norms & excl_norms)),
        ('scan.paths and scan.exclude', sorted(paths_norms & excl_norms)),
    ):
        if overlap:
            raise ConfigError(f"duplicate paths across {label}: {', '.join(overlap)}")
    return {
        'scan_config': config,
        'recorded': unique_recorded,
        'supported_count': len(seen_supported),
        'self_examples_count': self_examples_count,
        'unsupported_count': len(unsupported),
    }


# ---------------------------------------------------------------------------
# scan replay
# ---------------------------------------------------------------------------

def scan_units(repo_root: Path, cfg: dict, recorded: list[str]) -> list[str]:
    found: set[str] = set()
    extensions = cfg['include_extensions']
    missing_roots: list[str] = []
    for rel_root in cfg['roots']:
        examples_root = repo_root / rel_root
        if not examples_root.is_dir():
            missing_roots.append(f"{rel_root or '.'}/")
            continue
        found.update(
            path.relative_to(repo_root).as_posix()
            for path in examples_root.rglob('*')
            if path.suffix in extensions and path.is_file()
        )
    if missing_roots:
        raise ScanRootMissing(f"{', '.join(missing_roots)} not found under {repo_root}")
    # Let reconciliation report deleted, previously recorded files as unmatched.
    explicit = {path for path in cfg['paths'] if (repo_root / path).is_file()}
    invalid = set(cfg['paths']).difference(explicit, recorded)
    if invalid:
        raise ScanPathMissing(', '.join(sorted(invalid)))
    found.update(explicit)
    exclude = cfg['exclude']
    return sorted(path for path in found if not covered(path, exclude))


def materialize_skeleton(paths: list[str], root: Path) -> None:
    for relative in paths:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_text('', encoding='utf-8')


# ---------------------------------------------------------------------------
# reconciliation
# ---------------------------------------------------------------------------

def _matches_prefix(path: str, entry: str) -> bool:
    norm = entry.rstrip('/')
    return bool(norm) and (path == norm or path.startswith(norm + '/'))


def covered(path: str, covering: list[str]) -> bool:
    return any(_matches_prefix(path, entry) for entry in covering)


def reconcile(units: list[str], recorded: list[str]) -> dict:
    unique_units = list(dict.fromkeys(units))
    unique_recorded = list(dict.fromkeys(recorded))
    missing = [p for p in unique_units if not covered(p, unique_recorded)]
    unmatched = [r for r in unique_recorded if not _entry_matches(r, unique_units)]
    return {'missing': missing, 'unmatched': unmatched}


def _entry_matches(entry: str, units: list[str]) -> bool:
    return any(_matches_prefix(path, entry) for path in units)


# ---------------------------------------------------------------------------
# fetch layer (curl; retry once per §2.3; clone fallback on truncation)
# ---------------------------------------------------------------------------

def _http_json(url: str, token: str | None):
    command = ['curl', '-sSL', '--max-time', str(HTTP_TIMEOUT_SECONDS)]
    if token:
        command += ['-H', f'Authorization: Bearer {token}']
    command += ['-H', 'User-Agent: examples-check',
                '-o', '-', '-w', '\n%{http_code}', url]
    try:
        proc = subprocess.run(command, capture_output=True, text=True,
                              timeout=HTTP_TIMEOUT_SECONDS + 10)
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise FetchError(f'http request failed: {exc}') from exc
    if proc.returncode != 0:
        raise FetchError(f'curl exited {proc.returncode}')
    body, _, status = proc.stdout.rpartition('\n')
    try:
        payload = json.loads(body) if body.strip() else None
    except json.JSONDecodeError as exc:
        raise FetchError(f'invalid JSON from {url}: {exc}') from exc
    return int(status or 0), payload


def _walk_clone(repo: str, ref: str) -> tuple[list[str], str]:
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / 'repo'
        command = ['git', 'clone', '--quiet', '--depth', '1',
                   '--filter=blob:none', '--branch', ref,
                   f'https://github.com/{repo}.git', str(target)]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True,
                           timeout=CLONE_TIMEOUT_SECONDS)
            sha_proc = subprocess.run(
                ['git', '-C', str(target), 'rev-parse', 'HEAD^{tree}'],
                check=True, capture_output=True, text=True, timeout=30)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired,
                OSError) as exc:
            raise FetchError(f'clone fallback failed: {exc}') from exc
        paths = [p.relative_to(target).as_posix()
                 for p in sorted(target.rglob('*')) if p.is_file()]
        return paths, sha_proc.stdout.strip()


def fetch_tree(repo: str, default_branch: str,
               token: str | None, prefer_release: bool = True) -> dict:
    """Resolve the ref like the engine does and return the blob path list.

    Split-mode examples repos have no releases and always follow their own
    default branch (examples-template.yml checks them out without a ref),
    so prefer_release=False resolves the actual default branch from the
    repo metadata instead of trusting the workflow's default_branch input.
    """
    ref = default_branch
    ref_source = 'default-branch'
    if prefer_release:
        status, payload = _http_json(f'{API_BASE}/repos/{repo}/releases/latest',
                                     token)
        if status == 200 and isinstance(payload, dict) and payload.get('tag_name'):
            ref = str(payload['tag_name'])
            ref_source = 'release'
        elif status != 404:
            raise FetchError(f'releases/latest returned HTTP {status}')
    else:
        status, payload = _http_json(f'{API_BASE}/repos/{repo}', token)
        if status != 200 or not isinstance(payload, dict) \
                or not payload.get('default_branch'):
            raise FetchError(f'repos/{repo} returned HTTP {status}')
        ref = str(payload['default_branch'])
    status, payload = _http_json(
        f'{API_BASE}/repos/{repo}/git/trees/{ref}?recursive=1', token)
    if status != 200 or not isinstance(payload, dict):
        raise FetchError(f'trees/{ref} returned HTTP {status}')
    if payload.get('truncated'):
        paths, tree_sha = _walk_clone(repo, ref)
        return {'paths': paths, 'ref': ref, 'ref_source': ref_source,
                'tree_sha': tree_sha}
    paths = [entry['path'] for entry in payload.get('tree') or []
             if entry.get('type') == 'blob']
    return {'paths': paths, 'ref': ref, 'ref_source': ref_source,
            'tree_sha': str(payload.get('sha') or '')}


def fetch_tree_with_retry(repo: str, default_branch: str, token: str | None,
                          prefer_release: bool = True) -> dict:
    try:
        return fetch_tree(repo, default_branch, token, prefer_release)
    except FetchError as first:
        time.sleep(FETCH_RETRY_WAIT_SECONDS)
        try:
            return fetch_tree(repo, default_branch, token, prefer_release)
        except FetchError as second:
            raise FetchError(
                f'fetch failed after retry: {first}; {second}') from second


# ---------------------------------------------------------------------------
# per-project check
# ---------------------------------------------------------------------------

def _empty_project_result(project: str, scan_repo: str,
                          detail: str = '') -> dict:
    return {
        'project': project,
        'status': 'error',
        'scan_repo': scan_repo,
        'target_ref': '',
        'scanned_count': 0,
        'recorded_count': 0,
        'self_examples_count': 0,
        'supported_count': 0,
        'unsupported_count': 0,
        'missing_paths': [],
        'unmatched_paths': [],
        'detail': detail,
    }


def check_project(project: str, info: dict, manifest_path: Path,
                  fetcher) -> dict:
    """Return one projects[] entry; never raises (failures become statuses)."""
    scan_repo = info.get('examples_repo') or info.get('upstream_repo') or ''
    result = _empty_project_result(project, scan_repo)
    try:
        if not info.get('upstream_repo'):
            raise ConfigError('thin workflow lacks with.upstream_repo')
        manifest = load_manifest(manifest_path)
    except ConfigError as exc:
        result['detail'] = str(exc)
        return result
    recorded = manifest['recorded']
    result['recorded_count'] = len(recorded)
    result['self_examples_count'] = manifest['self_examples_count']
    result['supported_count'] = manifest['supported_count']
    result['unsupported_count'] = manifest['unsupported_count']
    cfg = manifest['scan_config']
    if not cfg['roots'] and not cfg['paths']:
        units: list[str] = []
    else:
        try:
            fetched = fetcher(result['scan_repo'], info['default_branch'])
        except FetchError as exc:
            result['detail'] = f'fetch-failed: {exc}'
            return result
        result['target_ref'] = fetched['ref']
        result['ref_source'] = fetched['ref_source']
        result['tree_sha'] = fetched['tree_sha']
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            materialize_skeleton(fetched['paths'], root)
            try:
                units = scan_units(root, cfg, recorded)
            except ScanRootMissing as exc:
                result['detail'] = f'scan-root-missing: {exc}'
                return result
            except ScanPathMissing as exc:
                result['detail'] = f'scan-path-missing: {exc}'
                return result
    result['scanned_count'] = len(units)
    outcome = reconcile(units, recorded)
    result['missing_paths'] = outcome['missing']
    result['unmatched_paths'] = outcome['unmatched']
    details = [f'{kind} {len(paths)}' for kind, paths in outcome.items() if paths]
    result['status'] = 'failed' if details else 'success'
    result['detail'] = ', '.join(details)
    return result


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def render_summary(result: dict) -> str:
    lines = [
        '## examples-check 对账结果',
        '',
        (f"total {len(result['projects'])}: "
         f"success {result['summary']['success']}, "
         f"failed {result['summary']['failed']}, "
         f"error {result['summary']['error']}"),
        '',
        '| project | status | scan_repo@ref | upstream_examples | self_examples | supported | unsupported | missing | unmatched | detail |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |',
    ]
    for entry in result['projects']:
        ref = entry.get('target_ref') or '–'
        checked = entry['status'] != 'error'
        detail = str(entry['detail']).replace('|', '\\|').replace('\n', ' ')
        lines.append(
            f"| {entry['project']} | {entry['status']} "
            f"| {entry['scan_repo']}@{ref} "
            f"| {entry['scanned_count'] if checked else '–'} "
            f"| {entry.get('self_examples_count', 0)} "
            f"| {entry.get('supported_count', 0)} "
            f"| {entry.get('unsupported_count', 0)} "
            f"| {len(entry['missing_paths']) if checked else '–'} "
            f"| {len(entry['unmatched_paths']) if checked else '–'} "
            f'| {detail} |')
    lines.extend([
        '',
        '### 字段说明',
        '',
        '- `upstream_examples`：按扫描规则筛选、去重并排除 `scan.exclude` 后的上游文件数。',
        '- `self_examples`：`supported` 中 `source: project` 的自写用例数，按配置去重，不参与上游对账。',
        '- `supported`：清单 `supported` 去重条目数（允许同路径多配置，含 `source: project`）。',
        '- `unsupported`：清单 `unsupported` 条目数。',
        '- `missing`：扫描到但未被清单覆盖的上游文件数，明细见 `missing_paths`。',
        '- `unmatched`：清单中未匹配到扫描文件的上游路径数，明细见 `unmatched_paths`。',
        '- `missing` 或 `unmatched` 任一大于 0，项目状态为 `failed`。',
    ])
    return '\n'.join(lines) + '\n'


def emit_annotations(result: dict) -> None:
    for entry in result['projects']:
        if entry['status'] == 'failed':
            for kind in ('missing', 'unmatched'):
                paths = entry[f'{kind}_paths']
                if not paths:
                    continue
                preview = ', '.join(paths[:ANNOTATION_LIMIT])
                extra = len(paths) - ANNOTATION_LIMIT
                suffix = f' (+{extra} more)' if extra > 0 else ''
                print(f"::error::{entry['project']} {kind} {len(paths)}: {preview}{suffix}")
        elif entry['status'] == 'error':
            print(f"::error::{entry['project']} {entry['detail']}")


def write_step_summary(text: str) -> None:
    path = os.environ.get('GITHUB_STEP_SUMMARY')
    if path:
        with open(path, 'a', encoding='utf-8') as handle:
            handle.write(text)


def git_ref() -> str:
    try:
        proc = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, timeout=15)
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        pass
    return 'unknown'


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def build_result(trigger: str, projects: list[dict]) -> dict:
    summary = {status: sum(1 for e in projects if e['status'] == status)
               for status in ('success', 'failed', 'error')}
    return {
        'schema_version': 1,
        'trigger': trigger,
        'run_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'workflows_ref': git_ref(),
        'summary': summary,
        'projects': projects,
    }


def run(args: argparse.Namespace) -> int:
    workflows_dir = Path(args.workflows_dir)
    projects_root = Path(args.projects_root)
    thin = load_thin_workflows(workflows_dir)
    if not thin:
        raise FatalError(f'no workflow under {workflows_dir} calls the engine')
    token = args.token or os.environ.get('GH_TOKEN') or None

    names = sorted(thin)
    projects: list[dict] = []
    for index, name in enumerate(names):
        if index and token:
            time.sleep(INTER_PROJECT_PAUSE_SECONDS)
        info = thin[name]
        prefer_release = not info.get('examples_repo')

        def fetcher(repo: str, branch: str, _t=token, _p=prefer_release) -> dict:
            return fetch_tree_with_retry(repo, branch, _t, _p)
        manifest_path = projects_root / name / 'examples_manifest.yaml'
        if not manifest_path.is_file():
            scan_repo = info.get('examples_repo') or info.get('upstream_repo') or ''
            projects.append(_empty_project_result(
                name, scan_repo, 'examples_manifest.yaml not found'))
            continue
        projects.append(check_project(name, info, manifest_path, fetcher))

    result = build_result(os.environ.get('GITHUB_EVENT_NAME') or 'manual',
                          projects)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n',
                      encoding='utf-8')
    summary_text = render_summary(result)
    sys.stdout.write(summary_text)
    emit_annotations(result)
    write_step_summary(summary_text)

    if result['summary']['failed'] or result['summary']['error']:
        return 1
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workflows-dir', default='.github/workflows',
                        help='Directory holding the thin example workflows')
    parser.add_argument('--projects-root', default='examples-guards',
                        help='Directory holding <name>/examples_manifest.yaml per project')
    parser.add_argument('--output', default='result.json',
                        help='Path of the aggregate result.json')
    parser.add_argument('--token', default='',
                        help='GitHub token (defaults to $GH_TOKEN)')
    args = parser.parse_args(argv)
    try:
        raise SystemExit(run(args))
    except FatalError as exc:
        print(f'fatal: {exc}', file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == '__main__':
    main()
