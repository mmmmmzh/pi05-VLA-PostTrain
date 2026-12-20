"""New-prefix worker; official reset/history and record/commit core reused."""
import argparse
import json
import math
import os
import resource
import time
import traceback
import numpy as np

from four_suite_worker import *
from moka_feedback_common import *


class FeedbackWorker(ModelWorker):
    def attempt_episode(self, task, row, initial_state, transaction, attempt, run_id):
        folder = self.episode_folder(self.slot)/('attempt%d' % attempt)
        folder.mkdir(parents=True, exist_ok=False)
        transaction_path = folder.parent/'transaction.json'
        started = time.time()
        prefix = PREFIX[self.model]
        self.client.restore(transaction['policy_rng'])
        restore_random_context(self.env, transaction['before_reset'])
        self.progress('reset')
        from four_suite_history import official_reset, static_context
        _,reset_calls=official_reset(self.env, record_path=folder/'reset_calls.json')
        obs = self.env.set_init_state(initial_state)
        dump(folder/'reset_context.json', dict(suite=SUITE, model=self.model,
            context=static_context(self.env), reset_calls=reset_calls))
        with transport_rng_guard():
            (folder/'reset_scene.xml').write_text(self.env.env.sim.model.get_xml())
        require(fingerprint(initial_state) == transaction['official_row_fingerprint'], 'IDENTITY: official row changed')
        reset_sha = fingerprint(obs)
        if transaction.get('reset_observation_sha256') is not None:
            require(reset_sha == transaction['reset_observation_sha256'], 'DIVERGENCE: reset observation on retry')
        else:
            transaction['reset_observation_sha256'] = reset_sha
            dump(transaction_path, transaction)
        warmup = []
        for step in range(10):
            obs, reward, done, _ = self.env.step([0.]*6+[-1.])
            warmup.append(dict(step=step, reward=float(reward), done=bool(done), observation_sha256=fingerprint(obs)))
        dump(folder/'warmup.json', warmup)
        require(not done and not self.env.check_success(), 'IDENTITY: official episode succeeded during dummy warmup')
        initial_sha = fingerprint(obs)
        start_rng = random_context(self.env)
        if transaction.get('start_observation_sha256') is not None:
            require(initial_sha == transaction['start_observation_sha256'], 'DIVERGENCE: settled observation on retry')
            require(start_rng == transaction['start_random_context'], 'DIVERGENCE: settled RNG on retry')
        else:
            transaction.update(start_observation_sha256=initial_sha, start_random_context=start_rng)
            dump(transaction_path, transaction)
        with transport_rng_guard():
            save_boundary(folder, 'initial', self.env, obs, task['prompt'])
        import imageio.v2 as imageio
        # Writer/transport are enclosed so incidental Python/NumPy draws cannot
        # change the environment's seed7 stream.
        with transport_rng_guard():
            writer = imageio.get_writer(str(folder/'agentview.mp4'), fps=20, codec='libx264',
                                       quality=7, macro_block_size=16, ffmpeg_log_level='error')
            writer.append_data(policy_input(obs, task['prompt'])['observation/image'])
        actions, rewards, dones, states, links = [], [], [], [], []
        states.append(policy_input(obs, task['prompt'])['observation/state'].copy())
        current_rng = self.client.snapshot()
        require(current_rng == transaction['policy_rng'], 'DIVERGENCE: begin key changed before inference')
        queries = 0
        transitions = (folder/'transitions.jsonl').open('x')
        query_log = (folder/'queries.jsonl').open('x')
        last_obs_sha = initial_sha
        try:
            done = False
            while len(actions) < MAX_STEPS and not done:
                self.progress('inference', control_steps=len(actions), query_ordinal=current_rng['query_ordinal'])
                inputs = policy_input(obs, task['prompt'])
                input_sha = fingerprint(inputs)
                request = dict(model=self.model, suite=SUITE, expected_rng=current_rng, input_sha256=input_sha,
                               request_id='%s_%s_t%02d_r%02d_q%03d' % (self.model, SUITE, task['id'], row, queries))
                before_context = random_context(self.env)
                rpc_start = time.perf_counter_ns()
                response = self.client.call(dict(inputs, **{REQUEST: request}))
                rpc_ms = (time.perf_counter_ns()-rpc_start)/1e6
                server_ms = response.get('server_timing', {}).get('infer_ms')
                require(type(server_ms) in (int,float) and math.isfinite(server_ms) and server_ms >= 0,
                        'IDENTITY: missing synchronized server timing')
                require(random_context(self.env) == before_context, 'DIVERGENCE: transport perturbed simulator RNG')
                audit = response[AUDIT]
                require(audit['before'] == current_rng and audit['input_sha256'] == input_sha
                        and audit['request_id'] == request['request_id'], 'IDENTITY: response/query mismatch')
                current_rng = audit['after']
                predicted = np.asarray(response['actions'])
                require(predicted.shape == (10, 7) and np.isfinite(predicted).all(), 'NONFINITE: invalid prediction')
                query_log.write(canonical(dict(ordinal=queries, start_control_step=len(actions), audit=audit,
                    input_state=inputs['observation/state'].tolist(), prompt=inputs['prompt'],
                    image_sha256={k: fingerprint(inputs[k]) for k in ['observation/image', 'observation/wrist_image']},
                    observation_sha256=last_obs_sha, predicted_actions=predicted.tolist(),
                    predicted_length=10, maximum_executed_prefix=prefix,
                    rpc_ms=rpc_ms, server_infer_ms=server_ms,
                    policy_dispatch_ms=response.get('policy_timing', {}).get('infer_ms'),
                    cold_service_query=bool(response.get('runtime_cold_query')))).decode()+'\n')
                query_log.flush()
                os.fsync(query_log.fileno())
                self.progress('execute', control_steps=len(actions), query_ordinal=current_rng['query_ordinal'])
                for offset in range(prefix):
                    if len(actions) >= MAX_STEPS or done:
                        break
                    command = predicted[offset].copy()
                    obs, reward, done, _ = self.env.step(command.tolist())
                    require(bool(done) == bool(self.env.check_success()), 'DIVERGENCE: native done/full task goal')
                    require(bool(np.isfinite(reward)), 'NONFINITE: environment reward')
                    next_sha = fingerprint(obs)
                    inputs_next = policy_input(obs, task['prompt'])
                    actions.append(command)
                    rewards.append(float(reward))
                    dones.append(bool(done))
                    states.append(inputs_next['observation/state'].copy())
                    links.append([queries, offset])
                    transitions.write(canonical(dict(control_step=len(actions), before_observation_sha256=last_obs_sha,
                        next_observation_sha256=next_sha, query=queries, offset=offset,
                        actual_action=command.tolist(), reward=float(reward), done=bool(done),
                        sim_time=float(self.env.env.sim.data.time))).decode()+'\n')
                    last_obs_sha = next_sha
                    with transport_rng_guard():
                        writer.append_data(inputs_next['observation/image'])
                transitions.flush()
                queries += 1
            self.progress('save_terminal', control_steps=len(actions))
            with transport_rng_guard():
                save_boundary(folder, 'terminal', self.env, obs, task['prompt'])
                np.savez_compressed(str(folder/'actual_transitions.npz'), actions=np.asarray(actions),
                    rewards=np.asarray(rewards), dones=np.asarray(dones, dtype=bool),
                    states=np.asarray(states), query_and_offset=np.asarray(links, dtype=np.int32))
        finally:
            transitions.close()
            query_log.close()
            with transport_rng_guard():
                writer.close()
        terminal_rng = self.client.snapshot()
        require(terminal_rng == current_rng, 'DIVERGENCE: terminal key changed without inference')
        artifact_bytes = sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())
        require(artifact_bytes < 32*2**20-2**20, 'SPACE: per-attempt artifacts exceed 32MiB reservation')
        usage = resource.getrusage(resource.RUSAGE_SELF)
        result = dict(status='valid', success=bool(done), model=self.model, suite=SUITE, task_id=task['id'], row=row,
            slot=self.slot, task=task['name'], prompt=task['prompt'], attempt=attempt, ledger_id=run_id,
            content_sha256=self.item['identity']['policy_content_sha256'], contract_sha256=self.contract_sha,
            official_row_sha256=task['rows_sha256'][row], official_row_fingerprint=fingerprint(initial_state),
            backend=os.environ.get('MUJOCO_GL'), control_steps=len(actions), dummy_steps=10, queries=queries,
            H=10, R=prefix, control_hz=20, task_budget_policy_steps=MAX_STEPS, terminal_observation_present=True,
            terminal_observation_sha256=fingerprint(obs), initial_observation_sha256=initial_sha,
            policy_rng_pre=transaction['policy_rng'], policy_rng_post=terminal_rng,
            random_context_pre=transaction['before_reset'], random_context_post=random_context(self.env),
            attempt_directory=str(folder.relative_to(BASE)), wall_seconds=time.time()-started,
            worker_cpu_seconds=usage.ru_utime+usage.ru_stime, worker_peak_rss_kib=usage.ru_maxrss,
            last_effective_state=10+len(actions), artifact_bytes_before_outcomes=artifact_bytes,
            timestamp=time.time())
        result['smoothness'] = smoothness(np.asarray(actions), np.asarray(states), prefix)
        result['latency_scope'] = 'server_infer_ms includes output synchronization; rpc_ms includes local transport; simulator waits during inference'
        dump(folder/'outcome.json', result)
        dump(folder.parent/'outcome.json', result)
        self.commit(result)
        self.ledger.finish(run_id, 'valid', result)
        return result

    def first_gate(self, result):
        if result['slot'] != 0:
            return
        from moka_feedback_audit import check_episode
        check_episode(BASE, self.episode_folder(0), result, None, self.contract_sha)
        dump(self.folder/'first_formal_release.json', dict(passed=True, model=self.model, suite=SUITE,
             outcome_sha256=sha(self.episode_folder(0)/'outcome.json'), contract_sha256=self.contract_sha,
             extra_policy_inferences=0, timestamp=time.time()))


def main(model, gpu, port):
    global BASE
    require(gpu in range(4) and port == PORT_BASE+gpu, 'IDENTITY: feedback worker GPU/port')
    bind_legacy(model)
    BASE = unit_path(model)
    worker = FeedbackWorker(model, port, gpu)
    try:
        code = worker.run()
    except BaseException as exc:
        error = traceback.format_exc()
        if 'BUDGET:' not in str(exc):
            worker.ledger.fault(model, error)
        worker.progress('stopped', error=str(exc), traceback=error)
        dump(worker.folder/'terminal_status.json', dict(status='infrastructure_pause', model=model,
             error=str(exc), traceback=error, timestamp=time.time()))
        code = 11 if 'BUDGET:' in str(exc) else 10
    if code:
        path = worker.folder/'terminal_status.json'
        terminal = read(path) if path.exists() else {}
        terminal.update(status='restart_required' if code == 21 else 'infrastructure_pause',
                        model=model, exit_code=code, next_slot=worker.slot, suite=SUITE,
                        scientific_coverage=worker.slot, timestamp=time.time())
        dump(path, terminal)
    return code
