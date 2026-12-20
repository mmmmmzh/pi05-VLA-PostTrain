"""Bounded Long evaluator for three ALL75 models and frozen-policy R2.

Entry points: prepare_unit(model, item), run_unit(model, gpu, port). Service and
worker are separate owned subprocess roles of this same isolated entry point.
"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time
import traceback
import urllib.request

from moka_feedback_common import *

STOP = threading.Event()


def role_command(role, model, gpu, port):
    require(role in ('service', 'worker'), 'IDENTITY: evaluation child role')
    executable = POLICY if role == 'service' else SIM
    return [str(executable), str(SCRIPTS/'moka_feedback_eval.py'), '--role', role,
            '--model', model, '--gpu', str(gpu), '--port', str(port)]


def process_identity(pid):
    from four_suite_run import process_identity as original
    return original(pid)


def validate_identity(identity, model, gpu, port, role, live=False):
    require(gpu in range(4) and port == PORT_BASE+gpu, 'IDENTITY: evaluation GPU/port')
    require(isinstance(identity, dict) and identity.get('pid', 0) > 0,
            'IDENTITY: child identity absent')
    command = role_command(role, model, gpu, port)
    require(identity.get('argv') == command and identity.get('command') == ' '.join(command),
            'IDENTITY: child command differs')
    require(identity.get('pgid') == identity['pid'] and identity.get('session_id') == identity['pid'],
            'IDENTITY: child is not in its owned session')
    require(type(identity.get('start_ticks')) is int, 'IDENTITY: child start ticks missing')
    if live:
        require(process_identity(identity['pid']) == identity, 'IDENTITY: child PID reused')
        values = dict(x.split(b'=', 1) for x in Path('/proc/%d/environ'%identity['pid']).read_bytes().split(b'\0') if b'=' in x)
        require(values.get(b'VLA_FEEDBACK_MODEL') == model.encode()
                and values.get(b'CUDA_VISIBLE_DEVICES') == str(gpu).encode()
                and values.get(b'VLA_PROJECT_ROOT') == str(ROOT).encode(),
                'IDENTITY: child environment owner differs')


def stop_identity(identity, model, gpu, port, role):
    if identity is None or process_identity(identity['pid']) is None:
        return 'already_exited'
    validate_identity(identity, model, gpu, port, role, live=True)
    os.killpg(identity['pgid'], signal.SIGTERM)
    end = time.monotonic()+15
    while time.monotonic() < end:
        if process_identity(identity['pid']) is None:
            return 'terminated'
        time.sleep(.05)
    validate_identity(identity, model, gpu, port, role, live=True)
    os.killpg(identity['pgid'], signal.SIGKILL)
    end = time.monotonic()+10
    while time.monotonic() < end:
        if process_identity(identity['pid']) is None:
            return 'killed'
        time.sleep(.05)
    raise RuntimeError('IDENTITY: owned evaluation child did not exit')


def heartbeat(record, pid, model, gpu, port, started, now=None):
    now = time.time() if now is None else now
    require(isinstance(record, dict), 'waiting_current_worker_heartbeat')
    require(all(record.get(k) == v for k, v in dict(pid=pid, model=model, suite=SUITE, gpu=gpu, port=port).items()),
            'IDENTITY: worker heartbeat owner')
    update, begin = record.get('updated_at'), record.get('phase_started_at')
    require(type(update) in (int,float) and type(begin) in (int,float)
            and math.isfinite(update) and math.isfinite(begin) and started <= begin <= update <= now,
            'IDENTITY: worker heartbeat timestamp')
    reset = record.get('phase') in ('reset', 'create_environment', 'environment_reset', 'environment_create')
    anchor = begin if reset else update
    return now-anchor <= (180 if reset else 420)


def reconcile(model, reason, record_fault=True):
    """Accept durable outcomes without repeating a simulator/policy execution."""
    l = ledger(model);folder=unit_path(model);handled=[]
    with l.db() as db:
        pending = db.execute("SELECT id,task,row,attempt FROM runs WHERE status='running'").fetchall()
    require(len(pending) <= 1, 'IDENTITY: multiple in-flight serial slots')
    for run_id, task, row, attempt in pending:
        episode=model_folder(model)/'episodes'/('t%02d_r%02d'%(task,row))
        published=episode/'outcome.json';durable=episode/('attempt%d'%attempt)/'outcome.json'
        if published.exists() or durable.exists():
            source=published if published.exists() else durable;raw=source.read_bytes();result=json.loads(raw)
            require(raw == canonical(result)+b'\n', 'IDENTITY: durable outcome encoding')
            require(result.get('status') == 'valid' and type(result.get('success')) is bool
                    and result.get('model') == model and result.get('suite') == SUITE
                    and result.get('ledger_id') == run_id and result.get('task_id') == task
                    and result.get('row') == row and result.get('attempt') == attempt
                    and result.get('slot') == task*50+row and result.get('R') == PREFIX[model]
                    and result.get('terminal_observation_present') is True,
                    'IDENTITY: durable outcome belongs to another slot')
            require(result['contract_sha256'] == digest(read(folder/'contract.json'))
                    and result['content_sha256'] == read(folder/'models.json')[model]['identity']['policy_content_sha256'],
                    'IDENTITY: durable outcome contract/weights')
            require(durable.exists() and durable.read_bytes() == raw, 'IDENTITY: durable attempt copy')
            expected=Path('models')/model/'episodes'/('t%02d_r%02d'%(task,row))/('attempt%d'%attempt)
            require(Path(result['attempt_directory']) == expected, 'IDENTITY: durable attempt path')
            transaction=read(episode/'transaction.json')
            require(transaction['policy_rng'] == result['policy_rng_pre']
                    and transaction['contract_sha256'] == result['contract_sha256'],
                    'IDENTITY: durable transaction')
            if not published.exists():
                dump(published, result)
            l.finish(run_id, 'valid', result);handled.append('valid')
        else:
            l.finish(run_id, 'infrastructure_failure', dict(error=reason, task_failure=False))
            if record_fault:
                l.fault(model, reason, run_id=run_id)
            handled.append('infrastructure_failure')
    return handled


def counts(model):
    rows=ledger(model).rows()
    return dict(valid=sum(x['status']=='valid' for x in rows),
                normal=sum(x['attempt']==0 for x in rows),
                retry=sum(x['attempt']==1 for x in rows),
                technical=len(ledger(model).technical_rows()))


def collect_unit(model):
    """Read existing episode artifacts; no model/simulator initialization."""
    rows=[];missing=[];timing={'cold':{'rpc_ms':[],'server_infer_ms':[]},
                             'warm':{'rpc_ms':[],'server_infer_ms':[]}}
    import numpy as np
    def stats(values):
        a=np.asarray(values,dtype=float)
        return dict(n=int(a.size),mean=float(a.mean()) if a.size else None,
            median=float(np.median(a)) if a.size else None,
            p95=float(np.percentile(a,95)) if a.size else None,
            maximum=float(a.max()) if a.size else None,
            total=float(a.sum()) if a.size else 0.,
            nominal_feedback_period_ms=PREFIX[model]*50,
            over_nominal_feedback_period_count=int((a>PREFIX[model]*50).sum()),
            over_nominal_feedback_period_fraction=float((a>PREFIX[model]*50).mean()) if a.size else None)
    for slot in range(500):
        task,row=divmod(slot,50);episode=model_folder(model)/'episodes'/('t%02d_r%02d'%(task,row))
        if not (episode/'outcome.json').exists():
            missing.append(slot);continue
        result=read(episode/'outcome.json');attempt=unit_path(model)/result['attempt_directory']
        query_rows=[json.loads(line) for line in (attempt/'queries.jsonl').read_text().splitlines() if line.strip()]
        local={'cold':{'rpc_ms':[],'server_infer_ms':[]},'warm':{'rpc_ms':[],'server_infer_ms':[]}}
        for q in query_rows:
            kind='cold' if q['cold_service_query'] else 'warm'
            for field in ('rpc_ms','server_infer_ms'):
                local[kind][field].append(q[field]);timing[kind][field].append(q[field])
        rows.append(dict(slot=slot,task_id=task,row=row,success=result['success'],
            control_steps=result['control_steps'],queries=result['queries'],R=result['R'],
            content_sha256=result['content_sha256'],contract_sha256=result['contract_sha256'],
            outcome_sha256=sha(episode/'outcome.json'),smoothness=result['smoothness'],
            latency={kind:{f:stats(values) for f,values in fields.items()} for kind,fields in local.items()}))
    tasks=[]
    for task in range(10):
        members=[r for r in rows if r['task_id']==task]
        tasks.append(dict(task_id=task,planned=50,valid=len(members),
            successes=sum(r['success'] for r in members),missing=50-len(members),
            control_steps=sum(r['control_steps'] for r in members),queries=sum(r['queries'] for r in members)))
    return dict(model=model,R=PREFIX[model],planned=500,valid=len(rows),missing=missing,
        successes=sum(r['success'] for r in rows),rows=rows,tasks=tasks,
        query_latency={kind:{f:stats(values) for f,values in fields.items()} for kind,fields in timing.items()},
        latency_scope='new-side observed timing only; legacy R5 latency unknown; simulator pauses during inference',
        noise_scope='continuous native key0 per model suite; paired official initialization rows, not equal per-action noise')


def service_main(model, gpu, port):
    require(gpu in range(4) and port==PORT_BASE+gpu, 'IDENTITY: service channel')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == str(gpu), 'IDENTITY: service visible GPU')
    dispatch_gate(model, full=True)
    _, _, old_service=bind_legacy(model)
    folder=unit_path(model);item=read(folder/'models.json')[model]
    for relative, expected in item['files'].items():
        require(sha(ROOT/relative)==expected, 'IDENTITY: model file '+relative)
    from moka_data import training_config
    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    import jax
    old_service.require_gpu_runtime(jax)
    policy=create_trained_policy(training_config(42,model), ROOT/item['checkpoint'])
    checkpoint=model_folder(model)/'checkpoint.json'
    resume=read(checkpoint)['policy_rng'] if checkpoint.exists() else None

    class TimedNative(old_service.NativeAuditedPolicy):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw);self.actual_calls=0

        def infer(self, obs):
            ordinary=old_service.CONTROL not in obs
            result=super().infer(obs)
            if ordinary:
                result['runtime_cold_query']=self.actual_calls==0
                self.actual_calls+=1
            return result

    wrapped=TimedNative(policy,model,item,resume)
    metadata=dict(policy.metadata,public_native_protocol=PROTOCOL,public_model=model,
        public_suite=SUITE,public_content_sha256=wrapped.content,
        public_service_sha256=sha(__file__),public_initial_state=wrapped.snapshot())
    dump(model_folder(model)/'service_ready.json',dict(metadata=metadata,pid=os.getpid(),suite=SUITE,
        port=port,gpu=str(gpu),timestamp=time.time(),policy_inferences=0))
    WebsocketPolicyServer(wrapped,host='127.0.0.1',port=port,metadata=metadata).serve_forever()


def _run_unit(model, gpu, port):
    """Run one frozen model serially through the 500 official Long slots."""
    import fcntl
    dispatch_gate(model, full=True)
    require(gpu in range(4) and port==PORT_BASE+gpu, 'IDENTITY: evaluator channel')
    folder=unit_path(model);outputs=model_folder(model);outputs.mkdir(parents=True,exist_ok=True)
    l=ledger(model)
    def status(phase, **kw):
        dump(folder/'progress.json',dict(protocol=NAME,model=model,suite=SUITE,R=PREFIX[model],
            gpu=gpu,port=port,phase=phase,updated_at=time.time(),counts=counts(model),**kw))
    def decision(reason):
        needs_decision(model,reason);status('needs_decision',reason=reason)
        return dict(model=model,status='paused',reason=reason,**counts(model))
    def health():
        try:
            with urllib.request.urlopen('http://127.0.0.1:%d/healthz'%port,timeout=1) as response:
                return response.status==200
        except Exception:return False
    def tail(path):
        if not path.exists():return ''
        with path.open('rb') as handle:
            handle.seek(max(0,path.stat().st_size-4000));return handle.read().decode(errors='replace')
    with (folder/'unit.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        saved=folder/'runtime.json'
        if saved.exists():
            old=read(saved)
            require(old['model']==model and old['protocol']==NAME,'IDENTITY: saved evaluation process owner')
            for role in ('worker','service'):
                stop_identity(old.get(role+'_identity'),model,old['gpu'],old['port'],role)
            reconcile(model,'InterruptedWorker: previous owned evaluation stopped')
        generation=0
        while counts(model)['valid']<500:
            if STOP.is_set() or l.stopped() or (BASE/'evaluation/NEEDS_DECISION.json').exists():
                return dict(model=model,status='paused',**counts(model))
            if counts(model)['technical']>=5:
                result=dict(model=model,status='closed',reason='unit technical budget exhausted',**counts(model))
                dump(folder/'terminal.json',result);return result
            space();generation+=1;server=worker=None;identities={};logs=[];worker_started=None
            try:
                with socket.socket() as handle:handle.bind(('127.0.0.1',port))
                env=environment(model,gpu);started=time.time()
                def spawn(role):
                    log=outputs/('%s_launch_%d_%d.log'%(role,os.getpid(),generation))
                    stream=log.open('ab',buffering=0);logs.append(stream)
                    process=subprocess.Popen(role_command(role,model,gpu,port),env=env,
                        stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    identity=process_identity(process.pid)
                    require(identity is not None,'IDENTITY: launched evaluation process missing')
                    validate_identity(identity,model,gpu,port,role,live=True)
                    identities[role]=identity
                    dump(saved,dict(protocol=NAME,model=model,gpu=gpu,port=port,
                        service_identity=identities.get('service'),worker_identity=identities.get('worker')))
                    return process,log
                server,server_log=spawn('service');status('service_starting')
                while True:
                    if STOP.is_set() or l.stopped() or (BASE/'evaluation/NEEDS_DECISION.json').exists():
                        return dict(model=model,status='paused',**counts(model))
                    ready=outputs/'service_ready.json'
                    if ready.exists():
                        receipt=read(ready)
                        if receipt.get('pid')==server.pid and receipt.get('timestamp',0)>=started and health():break
                    if server.poll() is not None:raise RuntimeError('ServiceStartupFailure: '+tail(server_log))
                    if time.time()-started>900:raise RuntimeError('ServiceReadinessTimeout:900seconds')
                    time.sleep(2)
                worker_started=time.time();worker,worker_log=spawn('worker');status('evaluating')
                while worker.poll() is None:
                    if STOP.is_set() or l.stopped() or (BASE/'evaluation/NEEDS_DECISION.json').exists():
                        return dict(model=model,status='paused',**counts(model))
                    if server.poll() is not None:raise RuntimeError('ServiceExitedDuringEpisode: '+tail(server_log))
                    path=outputs/'progress.json'
                    if path.exists():
                        record=read(path)
                        if record.get('pid')==worker.pid:
                            require(heartbeat(record,worker.pid,model,gpu,port,worker_started),'WorkerTimeout: stale heartbeat')
                            status('evaluating',worker_progress=record)
                        elif time.time()-worker_started>180:raise RuntimeError('WorkerTimeout: no current heartbeat')
                    elif time.time()-worker_started>180:raise RuntimeError('WorkerTimeout: no first heartbeat')
                    time.sleep(2)
                if worker.returncode==0:
                    require(counts(model)['valid']==500,'IDENTITY: worker finished without full coverage')
                    break
                if worker.returncode==21:
                    reconcile(model,'InterruptedWorker: service restart requested');continue
                if worker.returncode in (10,11):
                    terminal=read(outputs/'terminal_status.json') if (outputs/'terminal_status.json').exists() else {}
                    result=dict(model=model,status='paused' if l.stopped() else 'closed',
                        reason=terminal.get('error','worker stopped'),**counts(model))
                    dump(folder/'terminal.json',result);return result
                raise RuntimeError('WorkerExit%d: '%worker.returncode+tail(worker_log))
            except BaseException as error:
                message=str(error)
                if worker is not None:
                    stop_identity(identities.get('worker'),model,gpu,port,'worker')
                handled=reconcile(model,message)
                with l.db() as db:
                    recorded=worker_started is not None and db.execute('SELECT 1 FROM faults WHERE model=? AND stamp>=?',(model,worker_started)).fetchone()
                if 'infrastructure_failure' not in handled and not recorded:
                    if counts(model)['technical']<5:
                        l.technical(model,message,kind='startup' if worker is None else 'connection')
                    l.fault(model,message,run_id=model+'_startup_%d'%generation)
                dump(folder/('launch_failure_%d_%d.json'%(os.getpid(),generation)),
                    dict(error=message,traceback=traceback.format_exc(),task_failure=False))
                status('technical_failure',reason=message)
                if l.stopped():return decision(message)
            finally:
                errors=[]
                for role in ('worker','service'):
                    try:stop_identity(identities.get(role),model,gpu,port,role)
                    except BaseException as error:errors.append(str(error))
                for process in (worker,server):
                    if process is not None:
                        try:process.wait(timeout=2)
                        except subprocess.TimeoutExpired:errors.append('owned process not reaped')
                if errors:
                    needs_decision(model,'; '.join(errors))
                    raise RuntimeError('IDENTITY: evaluation child cleanup failed: '+'; '.join(errors))
                else:
                    reconcile(model,'DispatcherStopped: owned evaluation children exited',record_fault=False)
                    dump(saved,dict(protocol=NAME,model=model,gpu=gpu,port=port,worker_identity=None,service_identity=None))
                for stream in logs:stream.close()
        if STOP.is_set():
            return dict(model=model,status='paused',reason='coordinator stopped evaluation',**counts(model))
        from moka_feedback_audit import audit_unit
        audit=audit_unit(model)
        if not audit['passed']:return decision('IDENTITY: final evaluation artifact audit failed')
        dump(folder/'metrics_summary.json',collect_unit(model))
        result=dict(model=model,status='complete',R=PREFIX[model],**counts(model),
                    artifact_audit_sha256=sha(folder/'artifact_audit.json'))
        dump(folder/'terminal.json',result);status('complete')
        return result


def run_unit(model, gpu, port):
    try:
        result=_run_unit(model,gpu,port)
        result['scientific_complete']=result['status']=='complete' and result.get('valid')==500
        dump(unit_path(model)/'terminal.json',result)
        return result
    except BaseException as error:
        reason=str(error)
        needs_decision(model,reason)
        result=dict(model=model,status='paused',scientific_complete=False,reason=reason,**counts(model))
        dump(unit_path(model)/'terminal.json',result)
        raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--role',choices=['unit','service','worker','audit'],default='unit')
    parser.add_argument('--model',choices=list(PREFIX),required=True)
    parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--port',type=int,required=True)
    args=parser.parse_args()
    if args.role=='unit':
        signal.signal(signal.SIGTERM,lambda *unused:STOP.set())
        signal.signal(signal.SIGINT,lambda *unused:STOP.set())
    if args.role=='service':service_main(args.model,args.gpu,args.port)
    elif args.role=='worker':
        from moka_feedback_worker import main as worker_main
        raise SystemExit(worker_main(args.model,args.gpu,args.port))
    elif args.role=='audit':
        from moka_feedback_audit import audit_unit
        print(json.dumps(audit_unit(args.model)))
    else:
        result=run_unit(args.model,args.gpu,args.port)
        print(json.dumps(result))
        raise SystemExit(10 if result['status']=='paused' else 0)


if __name__=='__main__':
    main()
