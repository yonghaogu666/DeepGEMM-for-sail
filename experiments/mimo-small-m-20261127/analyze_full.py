"""Check full-model numerical gates and compare Graph replay measurements."""
import gzip
import json
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parent
report = {
    'scope': 'Complete MiMo-V3 target Verify4 forward, TP8/EP8/attention-DP8, synthetic KV16384, CUDA Graph; no draft or HTTP queue.',
    'throughput': 'Assumed accepted tokens = per-rank batch * 8 ranks * 3.25; also report actual verify query rows.',
    'runs': {},
}
for folder in sorted(ROOT.glob('full-*')):
    if not folder.is_dir() or not (folder / 'summary.json').is_file():
        continue
    points = json.loads((folder / 'summary.json').read_text())
    verdict = json.loads((folder / 'verdict.json').read_text())
    assert verdict['status'] == 'pass', folder
    logits = [json.loads(p.read_text()) for p in folder.glob('logits-*.json')]
    assert len(logits) == 16, (folder, len(logits))
    assert all(d['bit_identical'] and d['graph'] and d['finite_masks_identical'] and d['max_abs_error'] == 0 for d in logits)
    inputs = [json.loads(p.read_text()) for p in folder.glob('verify-inputs-*.json')]
    kv = [json.loads(p.read_text()) for p in folder.glob('kv-fingerprints-*.json')]
    assert len(inputs) == 16 and len(kv) == 8
    assert all(d['reference_bit_identical'] for d in inputs + kv)
    storage = [json.loads(p.read_text()) for p in folder.glob('expert-storage-*.json')]
    assert len(storage) == 8 and all(len(rank) == 46 for rank in storage)
    assert all(layer['precision'] == 'w4a8' and all(layer['parameters'][key]['dtype'] == 'torch.uint8' for key in ('w13_weight', 'w2_weight')) for rank in storage for layer in rank)
    run = {'correctness': {'all_16_rank_case_logits_bit_identical': True, 'input_hashes_and_sampled_kv_fingerprints_identical': True, 'all_46_moe_layers_uint8_weights': True}, 'points': {}}
    imports = [json.loads(p.read_text()) for p in folder.glob('candidate-import-rank*.json')]
    if imports:
        assert len(imports) == 8 and len({p['extension_sha256'] for p in imports}) == 1
        run['candidate_imports'] = imports
    for p in points:
        assert p['status'] == 'pass' and all(p['can_run_graph_per_rank'])
        run['points'][str(p['batch_size'])] = {k: p[k] for k in (
            'step_ms', 'step_ms_p50', 'step_ms_p95', 'reps', 'global_tokens_per_second',
            'mean_per_gpu_tokens_per_second', 'verify_query_tokens_per_second')}
    profile = folder / 'profile'
    if (profile / 'summary.json').is_file():
        summaries = json.loads((profile / 'summary.json').read_text())
        assert all(p['status'] == 'pass' for p in summaries)
        for case in summaries:
            b = case['case']['batch_size']
            point = profile / 'points' / f'decode_b{b}_kv16384_verify4'
            rank_rows = []
            for rank in range(8):
                boundaries = json.loads((point / f'clean_rank{rank}/boundaries.json').read_text())
                assert boundaries['status'] == 'pass' and boundaries['graph_launches'] == 1
                assert not boundaries['capture_apis_in_target'] and boundaries['unowned_overlap_events'] == 0
                with gzip.open(point / f'clean_rank{rank}/forward.trace.json.gz', 'rt') as f:
                    kernels = [e for e in json.load(f)['traceEvents'] if e.get('cat') == 'kernel']
                l1 = [e for e in kernels if 'mega_moe_l1' in e['name']]
                l2 = [e for e in kernels if 'mega_moe_l2' in e['name']]
                assert len(l1) == len(l2) == 46, (folder, b, rank, len(l1), len(l2))
                fw = boundaries['forwards'][0]
                rank_rows.append({'rank': rank, 'gpu_span_ms': (fw['gpu_end_us'] - fw['gpu_begin_us']) / 1000,
                                  'l1_sum_ms': sum(e['dur'] for e in l1) / 1000,
                                  'l2_sum_ms': sum(e['dur'] for e in l2) / 1000,
                                  'l1_resources': l1[0]['args'], 'l1_name': l1[0]['name']})
            run['points'][str(b)]['profile'] = {
                'graph_launches_per_rank': 1, 'l1_count_per_rank': 46, 'l2_count_per_rank': 46,
                'max_rank_gpu_span_ms': max(r['gpu_span_ms'] for r in rank_rows),
                'mean_rank_l1_sum_ms': st.mean(r['l1_sum_ms'] for r in rank_rows),
                'mean_rank_l2_sum_ms': st.mean(r['l2_sum_ms'] for r in rank_rows),
                'overlap_caveat': 'Kernel sums can overlap shared experts; not exclusive critical-path attribution.',
                'rank_measurements': rank_rows}
    report['runs'][folder.name] = run

base_runs = [v for k, v in report['runs'].items() if k == 'full-base' or k.startswith('full-base-repeat')]
for name, run in report['runs'].items():
    for b, point in run['points'].items():
        base = st.mean(r['points'][b]['step_ms'] for r in base_runs)
        point['baseline_run_mean_step_ms'] = base
        point['throughput_gain_percent_vs_baseline_run_mean'] = 100 * (base / point['step_ms'] - 1)

report['repeatability'] = {}
for variant in ('base', 'small-m', 'rolling', 'combined'):
    runs = [r for name, r in report['runs'].items() if name == 'full-' + variant or name.startswith('full-' + variant + '-repeat')]
    if not runs:
        continue
    report['repeatability'][variant] = {}
    for batch in ('8', '32'):
        means = [r['points'][batch]['step_ms'] for r in runs]
        latency = st.mean(means)
        tokens = int(batch) * 8 * 3.25
        prior = st.mean(r['points'][batch]['step_ms'] for r in base_runs)
        row = {'independent_runs': len(runs), 'repetitions_per_run': 30,
               'run_means_ms': means, 'mean_step_ms': latency,
               'global_tokens_per_second': tokens * 1000 / latency,
               'per_card_tokens_per_second': tokens * 1000 / latency / 8,
               'gain_percent_vs_base': 100 * (prior / latency - 1)}
        rolling = report['runs'].get('full-rolling')
        if rolling:
            row['gain_percent_vs_rolling_single_run'] = 100 * (rolling['points'][batch]['step_ms'] / latency - 1)
        report['repeatability'][variant][batch] = row

(ROOT / 'full-summary.json').write_text(json.dumps(report, indent=2) + '\n')
for name, run in report['runs'].items():
    for b, p in run['points'].items():
        print(name, 'batch/rank', b, 'ms', round(p['step_ms'], 4), 'global tok/s', round(p['global_tokens_per_second'], 2),
              'per-card tok/s', round(p['mean_per_gpu_tokens_per_second'], 2),
              'gain%', round(p['throughput_gain_percent_vs_baseline_run_mean'], 3),
              'L1 ms', round(p.get('profile', {}).get('mean_rank_l1_sum_ms', 0), 4))
