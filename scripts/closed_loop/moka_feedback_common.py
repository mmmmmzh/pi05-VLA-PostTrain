"""Isolated, bounded official Long evaluation for coverage and prefix studies.

Old four-suite files and results are read-only dependencies. A unit freezes its
own model manifest when that checkpoint is complete; later checkpoints cannot
alter an already-running unit's identity.
"""
import contextlib
import importlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

import moka_coverage75_protocol as parent

ROOT, BASE, NAME = parent.ROOT, parent.BASE, parent.NAME
SUITE = 'libero_10'
PREFIX = dict(ALL75_seed42=5, ALL75_seed43=5, ALL75_seed44=5, F_R2=2)
PORT_BASE = 8940
POLICY = ROOT/'openpi/.venv/bin/python'
SIM = ROOT/'envs/libero-py38/bin/python'
SCRIPTS = ROOT/'vla/scripts'
PUBLIC_BASE = ROOT/'outputs/libero_four_suite_fsr_official_v1_20261023'
OLD_LONG = ROOT/'outputs/libero10_public_fsr_v1_20261017'
VENDOR = OLD_LONG/'assets/LIBERO'
PROTOCOL = 'coverage-feedback-native-jax-v1'
MAX_STEPS = 520
require, read, sha, digest, canonical, dump = (
    parent.require, parent.read, parent.sha, parent.digest, parent.canonical, parent.dump)


def unit_path(model):
    require(model in PREFIX, 'IDENTITY: unapproved evaluation model')
    return BASE/'evaluation'/model


def model_folder(model):
    return unit_path(model)/'models'/model


def write_once(path, value):
    if Path(path).exists():
        require(read(path) == value, 'IDENTITY: evaluation freeze would change '+str(path))
    else:
        dump(path, value)


def prepare_unit(model, item):
    """Freeze a complete checkpoint, old Long provenance and new source pins."""
    folder = unit_path(model)
    cfg = parent.config()
    require(cfg['evaluation']['models'][model] == PREFIX[model], 'IDENTITY: prefix differs from approval')
    require(isinstance(item.get('identity', {}).get('policy_content_sha256'), str),
            'IDENTITY: model content fingerprint missing')
    require(item.get('files') and item.get('checkpoint'), 'IDENTITY: incomplete model manifest')
    for relative, expected in item['files'].items():
        require(sha(ROOT/relative) == expected, 'IDENTITY: completed checkpoint file differs '+relative)
    old_contract = read(PUBLIC_BASE/'contract.json')
    for relative, expected in old_contract['source_sha256'].items():
        require(sha(ROOT/relative) == expected, 'IDENTITY: old evaluated implementation changed '+relative)
    tasks_path = PUBLIC_BASE/'suites'/SUITE/'tasks.json'
    tasks = read(tasks_path)
    require(len(tasks) == 10 and all(len(t['rows_sha256']) == 50 for t in tasks),
            'IDENTITY: official Long ten tasks/fifty rows')
    require(all(t['max_policy_steps'] == MAX_STEPS for t in tasks), 'IDENTITY: Long policy budget')
    old_audit_path = OLD_LONG/'receipts/amended_artifact_audit.json'
    old_audit = read(old_audit_path)
    require(old_audit.get('passed') is True and old_audit.get('audited_slots') == 3500,
            'IDENTITY: reused Long audit is not complete')
    models = read(OLD_LONG/'models.json')
    require(item['identity'].get('norm_stats_sha256') == models['F']['identity'].get('norm_stats_sha256'),
            'IDENTITY: evaluation normalization differs from the starting policy')
    if model == 'F_R2':
        require(item['identity']['policy_content_sha256'] == models['F']['identity']['policy_content_sha256'],
                'IDENTITY: prefix experiment is not the frozen starting policy')
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'config').mkdir(exist_ok=True)
    source_config = PUBLIC_BASE/'suites'/SUITE/'config/config.yaml'
    target_config = folder/'config/config.yaml'
    if target_config.exists():
        require(target_config.read_bytes() == source_config.read_bytes(), 'IDENTITY: LIBERO config changed')
    else:
        shutil.copyfile(source_config, target_config)
    write_once(folder/'tasks.json', tasks)
    write_once(folder/'models.json', {model: item})
    sources = dict(old_contract['source_sha256'])
    for path in sorted(SCRIPTS.glob('moka_feedback_*.py')):
        sources[str(path.relative_to(ROOT))] = sha(path)
    for name in ('moka_coverage75_protocol.py', 'moka_data.py'):
        path = SCRIPTS/name
        sources[str(path.relative_to(ROOT))] = sha(path)
    contract = dict(protocol=NAME, unit=model, suite=SUITE, H=10, R=PREFIX[model],
        max_policy_steps=MAX_STEPS, dummy_steps=10, control_hz=20, normal_runs=500,
        technical_events=5, single_slot_retry_cap=1, task_order_index=0,
        environment_seed=7, policy_rng='native_key0_continuous_per_model_suite',
        parent_config_sha256=sha(BASE/'approved_config.json'), source_sha256=sources,
        asset_sha256=dict(old_contract.get('asset_sha256', {})),
        tasks_sha256=sha(folder/'tasks.json'), models_sha256=sha(folder/'models.json'),
        config_sha256=sha(target_config), old_contract_path=str(PUBLIC_BASE/'contract.json'),
        old_contract_sha256=sha(PUBLIC_BASE/'contract.json'),
        old_long_audit_path=str(old_audit_path), old_long_audit_sha256=sha(old_audit_path),
        old_long_model_manifest_sha256=sha(OLD_LONG/'models.json'),
        old_long_reference_models=['F', 'S_seed42', 'S_seed43', 'S_seed44'],
        old_r5_latency='not saved; not reconstructed or rerun',
        noise_pairing='same official initialization rows; different query cadence changes native keys',
        dependency_receipt_sha256=sha(OLD_LONG/'receipts/osmesa_dependencies.json'))
    write_once(folder/'contract.json', contract)
    return contract


def verify_unit(model):
    folder = unit_path(model)
    c = read(folder/'contract.json')
    require(c['protocol'] == NAME and c['unit'] == model and c['suite'] == SUITE
            and c['R'] == PREFIX[model] and c['H'] == 10, 'IDENTITY: evaluation unit contract')
    require(sha(BASE/'approved_config.json') == c['parent_config_sha256'], 'IDENTITY: approval changed')
    for relative, expected in c['source_sha256'].items():
        require(sha(ROOT/relative) == expected, 'IDENTITY: evaluation dependency changed '+relative)
    for relative, expected in c['asset_sha256'].items():
        parent.verify(ROOT/relative, expected)
    for name, field in (('tasks.json', 'tasks_sha256'), ('models.json', 'models_sha256'),
                        ('config/config.yaml', 'config_sha256')):
        require(sha(folder/name) == c[field], 'IDENTITY: frozen unit file changed '+name)
    for field in ('old_contract', 'old_long_audit'):
        require(sha(c[field+'_path']) == c[field+'_sha256'], 'IDENTITY: old reference audit changed')
    require(sha(OLD_LONG/'models.json') == c['old_long_model_manifest_sha256'],
            'IDENTITY: reused Long model manifest changed')
    receipt = OLD_LONG/'receipts/osmesa_dependencies.json'
    require(sha(receipt) == c['dependency_receipt_sha256'], 'IDENTITY: renderer receipt changed')
    for item in read(receipt)['library_files']:
        require(sha(item['path']) == item['sha256'], 'IDENTITY: renderer dependency changed')
    return c


def space():
    return parent.space()


def needs_decision(model, reason):
    path=BASE/'evaluation'/'NEEDS_DECISION.json'
    if not path.exists():
        try:
            dump(path,dict(protocol=NAME, model=model, reason=reason, paused=True),exclusive=True)
        except FileExistsError:
            pass


def ledger(model):
    from four_suite_common import Ledger

    class UnitLedger(Ledger):
        def __init__(self):
            super().__init__(path=unit_path(model)/'ledger.sqlite', suite=SUITE)

        def _allowed(self, name):
            require(name == model, 'IDENTITY: unit ledger model differs')

        def fault(self, name, message, run_id=None):
            result = super().fault(name, message, run_id)
            if result:
                needs_decision(model, result[0])
            return result

    return UnitLedger()


def dispatch_gate(model, full=False):
    require(not (BASE/'evaluation'/'NEEDS_DECISION.json').exists(),
            'IDENTITY: evaluation requires a decision')
    require(not ledger(model).stopped(), 'evaluation unit breaker is open')
    cfg = parent.config()
    require(cfg['evaluation']['models'][model] == PREFIX[model], 'IDENTITY: approved model/prefix')
    if full:
        verify_unit(model)
    space()


def environment(model, gpu):
    from four_suite_common import environment as old_environment
    e = old_environment(gpu, 'osmesa', suite=SUITE)
    e.update(VLA_FEEDBACK_MODEL=model, LIBERO_CONFIG_PATH=str(unit_path(model)/'config'),
        JAX_COMPILATION_CACHE_DIR=str(BASE/'evaluation/cache/jax'),
        XDG_CACHE_HOME=str(unit_path(model)/'cache/xdg'),
        MPLCONFIGDIR=str(unit_path(model)/'cache/matplotlib'),
        PYTHONDONTWRITEBYTECODE='1')
    return e


def bind_legacy(model):
    """Process-local adapter only; no legacy file or output is mutated."""
    import four_suite_worker as w
    import four_suite_history as h
    import four_suite_service as s
    folder = unit_path(model)
    for module in (w, h):
        module.BASE, module.SUITE, module.MAX_STEPS = folder, SUITE, MAX_STEPS
        module.size = lambda *a, **kw: space()
    w.ORDER = list(PREFIX)
    w.Ledger = lambda: ledger(model)
    w.audit_sources = lambda: verify_unit(model)
    w.dispatch_gate = lambda full=False: dispatch_gate(model, full)
    w.PROTOCOL = PROTOCOL
    s.SUITE, s.PROTOCOL = SUITE, PROTOCOL
    return w, h, s


def query_count(steps, prefix):
    require(type(steps) is int and steps > 0 and prefix in (2, 5), 'IDENTITY: action horizon/count')
    return (steps+prefix-1)//prefix


def smoothness(actions, states, prefix):
    """Dimension-separated command variation and actual end-effector motion."""
    a, s = np.asarray(actions), np.asarray(states)
    require(a.ndim == 2 and a.shape[1] == 7 and s.shape == (len(a)+1, 8), 'IDENTITY: smoothness shapes')
    require(np.isfinite(a).all() and np.isfinite(s).all(), 'NONFINITE: smoothness input')
    def stats(v):
        v = np.asarray(v)
        return dict(count=int(v.size), mean=float(v.mean()) if v.size else None,
                    p95=float(np.percentile(v, 95)) if v.size else None)
    boundary = (np.arange(1, len(a)) % prefix) == 0
    out = {}
    for name, sl in [('translation_command', slice(0, 3)), ('rotation_command', slice(3, 6)),
                     ('gripper_command', slice(6, 7))]:
        difference = np.linalg.norm(np.diff(a[:, sl], axis=0), axis=1)
        out[name] = dict(all_steps=stats(difference), replanning_boundary=stats(difference[boundary]),
                         within_prefix=stats(difference[~boundary]))
    delta = np.diff(s[:, :3], axis=0)
    out['eef_translation'] = dict(path_length_m=float(np.linalg.norm(delta, axis=1).sum()),
        acceleration_norm_m_s2=stats(np.linalg.norm(np.diff(delta, axis=0), axis=1)/(0.05**2)))
    out['scope'] = 'simulation command variation and end-effector translation; not joint jitter or real-robot safety'
    return out
