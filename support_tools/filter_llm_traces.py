#!/usr/bin/env python3
"""Copy the LLM traces that belong to a completed Router eval into a second, filtered dataset.

Reads the raw traces dataset (uploaded by upload_llm_traces.py on every station) and the Router's Open
Track export, and keeps each trace it can tie to a completed eval:

  station     the station's uploader already knew the eval (the trace's session.json has its ID)
  time+task   same robot; the model is the Router policy on side A or B; the eval started at most
              40 min before the trace's first LLM call, and its result was submitted after that call; its task
              is the trace's goal, word for word

Only traces timed against the Client's recording are kept (run s and frame filled in; the station's uploader
does that once it finds the eval's recording); the others come in once their station uploads them again.
At most one trace is kept per eval side: a station match first, else the latest trace. A time+task match is
flagged ambiguous when another eval also fitted it, or another trace fitted the same eval side.

The filtered dataset is the raw one's name plus "-filtered". Its layout (private; UTC+8 times, as in raw):
  README.md             counts per robot and model, how traces were matched, the columns
  traces.csv, .jsonl    one row per trace, with its eval's Router result for its side
  evals.csv             one row per eval: the Router export row and the paths of its A and B traces
  <robot>/<model>/<YYYY-MM-DD>_<HHMMSS>_ev-xxxxxxxx_<side>/    one trace, named by when its eval started;
      eval.json         the Router export row     both sides of an eval share the date, time and eval ID
      summary.md, session.json, timeline.jsonl, calls.jsonl, transcript.jsonl   (copied from the raw dataset)
  state.json            what has been copied, so each run copies only new or changed traces

Settings come from the environment (GitHub Actions secrets), else from hermes/.env, which git ignores:
  HF_TOKEN, RAW_TRACES_REPO (the raw dataset's ID), ROUTER_EXPORT_URL, ROUTER_EXPORT_TOKEN
They are kept out of this file and out of its output, because hermes and its Actions logs are public.
Each run is safe to repeat and prints only counts.

    python3 filter_llm_traces.py
    python3 filter_llm_traces.py --dry-run    # match, and write the tables to ./filtered-preview only
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from huggingface_hub.hf_api import RepoFile


def load_env():
    """Fill in settings missing from the environment from hermes/.env (git-ignored)."""
    env = Path(__file__).resolve().parent.parent / '.env'
    for line in env.read_text().splitlines() if env.is_file() else []:
        key, sep, value = line.partition('=')
        if sep and not key.lstrip().startswith('#'):
            os.environ.setdefault(key.strip(), value.strip())
    missing = [k for k in ('HF_TOKEN', 'RAW_TRACES_REPO', 'ROUTER_EXPORT_URL', 'ROUTER_EXPORT_TOKEN') if not os.environ.get(k)]
    if missing:
        sys.exit(f"set {', '.join(missing)} in the environment or in hermes/.env")


load_env()
RAW = os.environ['RAW_TRACES_REPO']
FILTERED = RAW + '-filtered'
EXPORT_URL = os.environ['ROUTER_EXPORT_URL']
TRACE_FILES = ('summary.md', 'session.json', 'timeline.jsonl', 'calls.jsonl', 'transcript.jsonl')
BEFORE_S, AFTER_S = 40 * 60, 60  # an eval starts at most 40 min before its trace's first LLM call
LOCAL = dt.timezone(dt.timedelta(hours=8))  # the stations' time zone, as in the raw dataset
BATCH = 200  # traces per commit
TRACE_FIELDS = ['robot', 'eval_date', 'eval_time', 'eval_id', 'side', 'model', 'policy', 'opponent', 'result',
                'partial_success', 'opponent_partial_success', 'instruction', 'scene', 'institution', 'country',
                'evaluator', 'confidence', 'difficulty', 'feedback', 'inference_mode', 'trace_start', 'stop_reason',
                'llm_calls', 'readable_reasoning_calls', 'run_id', 'log_id', 'match', 'ambiguous', 'path', 'raw_path']


def when(text):
    return dt.datetime.fromisoformat(text.replace('Z', '+00:00')).timestamp()


def words(text):
    return ' '.join((text or '').lower().split())


def router_evals(token):
    """evaluation_id -> its row in the Router's Open Track export (completed evals only)."""
    request = urllib.request.Request(EXPORT_URL, headers={'Authorization': f'Bearer {token}'})
    for attempt in range(3):  # the API can take a while to wake up
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                text = response.read().decode('utf-8-sig')
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(30)
    return {e['evaluation_id']: e for e in csv.DictReader(io.StringIO(text)) if e['eval_time']}


def raw_folders(api, revision):
    """traces/<date>/<name> -> {file name: blob id}, for every trace folder in the raw dataset."""
    folders = {}
    for item in api.list_repo_tree(RAW, repo_type='dataset', revision=revision, path_in_repo='traces', recursive=True):
        if isinstance(item, RepoFile) and item.path.count('/') == 3:
            folder, name = item.path.rsplit('/', 1)
            folders.setdefault(folder, {})[name] = item.blob_id
    return folders


def read_trace(folder, blobs, revision):
    """What matching needs from one raw trace: its session.json, and its goal from transcript.jsonl."""
    def text(name):
        return Path(hf_hub_download(RAW, f'{folder}/{name}', repo_type='dataset', revision=revision)).read_text(encoding='utf-8')
    s = json.loads(text('session.json'))
    goal = None
    for line in (text('transcript.jsonl').splitlines() if 'transcript.jsonl' in blobs else []):
        m = json.loads(line) if line.strip() else {}
        if m.get('role') == 'user' and isinstance(m.get('content'), str) and m['content'].startswith('Goal:'):
            goal = m['content'][len('Goal:'):].strip()
            break
    ev = s.get('eval') or {}
    return {'robot': s.get('robot_type'), 'model': (s.get('model') or {}).get('name'), 'start': s.get('start_time'),
            'run_id': s.get('run_id'), 'log_id': s.get('log_id'), 'goal': goal, 'station_eval': ev.get('eval_id'),
            'station_side': ev.get('side'), 'offline': bool(ev.get('offline')), 'stop_reason': s.get('stop_reason'),
            'llm_calls': s.get('llm_calls'), 'readable_reasoning_calls': s.get('calls_with_readable_reasoning'),
            'aligned': bool(s.get('time_alignment'))}


def match(traces, evals):
    """raw folder -> (eval ID, side, how it was matched, whether that match is ambiguous)."""
    by_policy = {}
    for e in evals.values():
        for side in 'AB':
            key = (e['robot'], e[f'policy_{side.lower()}'].split('@')[0])
            by_policy.setdefault(key, []).append((when(e['eval_time']), side, e['evaluation_id']))
    found = []
    for folder, t in traces.items():
        if t['run_id'] == 'router-run' or not (t['robot'] and t['model'] and t['start']):
            continue  # router-run: a policy-server test, not an eval
        if not t['aligned']:
            continue  # no run s or frame: its station has not found the eval's recording (yet)
        start = when(t['start'])
        if t['station_eval']:
            if t['station_eval'] in evals and not t['offline']:
                found.append((1, start, folder, t['station_eval'], t['station_side'], 'station', 1))
            continue  # its eval is known but not completed on the Router (yet)
        policy = t['model'].replace('.', '-') + '-' + t['robot'].replace('_', '-')
        # The trace starts before the eval's result was submitted: this keeps out a run of a lost eval (one that never
        # reached the Router) held just after a completed eval with the same model and task.
        fits = [c for c in by_policy.get((t['robot'], policy), [])
                if start - BEFORE_S <= c[0] <= start + AFTER_S and start < when(evals[c[2]]['created_utc'])
                and t['goal'] and words(evals[c[2]]['instruction']) == words(t['goal'])]
        if fits:
            _, side, eval_id = max(fits)  # the latest eval that started before the trace
            found.append((0, start, folder, eval_id, side, 'time+task', len(fits)))
    claims = {}
    for _, _, folder, eval_id, side, how, fitted in sorted(found):  # later wins: station, then the latest trace
        contested = how == 'time+task' and (eval_id, side) in claims
        claims[(eval_id, side)] = (folder, how, fitted > 1 or contested)
    return {folder: (eval_id, side, how, ambiguous) for (eval_id, side), (folder, how, ambiguous) in claims.items()}


def trace_folder(e, side, model):
    local = dt.datetime.fromtimestamp(when(e['eval_time']), LOCAL)
    return f"{e['robot']}/{model}/{local:%Y-%m-%d_%H%M%S}_ev-{e['evaluation_id'].split('_')[-1][:8]}_{side}"


def trace_row(t, e, side, how, ambiguous, path, folder):
    other = 'B' if side == 'A' else 'A'
    return {'robot': e['robot'], 'eval_date': f"{dt.datetime.fromtimestamp(when(e['eval_time']), LOCAL):%Y-%m-%d}",
            'eval_time': e['eval_time'],
            'eval_id': e['evaluation_id'], 'side': side, 'model': t['model'], 'policy': e[f'policy_{side.lower()}'],
            'opponent': e[f'policy_{other.lower()}'],
            'result': 'tie' if e['winner'] == 'tie' else 'won' if e['winner'] == side else 'lost',
            'partial_success': e[f'partial_success_{side.lower()}'],
            'opponent_partial_success': e[f'partial_success_{other.lower()}'],
            **{k: e[k] for k in ('instruction', 'scene', 'institution', 'country', 'evaluator', 'confidence',
                                 'difficulty', 'feedback', 'inference_mode')},
            'trace_start': t['start'], **{k: t[k] for k in ('stop_reason', 'llm_calls', 'readable_reasoning_calls',
                                                           'run_id', 'log_id')},
            'match': how, 'ambiguous': ambiguous, 'path': path, 'raw_path': folder}


def to_csv(rows, fields):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def readme(rows, n_evals):
    robots = sorted({r['robot'] for r in rows})
    counts = Counter((r['model'], r['robot']) for r in rows)
    table = ['| model | ' + ' | '.join(robots) + ' | total |', '|---|' + '---:|' * (len(robots) + 1)]
    for model in sorted({r['model'] for r in rows}):
        table.append(f'| {model} | ' + ' | '.join(str(counts[(model, b)] or '') for b in robots)
                     + f' | {sum(counts[(model, b)] for b in robots)} |')
    table.append('| **total** | ' + ' | '.join(f"**{sum(1 for r in rows if r['robot'] == b)}**" for b in robots)
                 + f' | **{len(rows)}** |')
    return '\n'.join([
        '---', 'configs:', '- config_name: traces', '  data_files: traces.csv', '  default: true',
        '- config_name: evals', '  data_files: evals.csv', '---', '',
        '# RoboColosseum LLM traces, filtered', '',
        f'The LLM traces from [{RAW}](https://huggingface.co/datasets/{RAW}) that belong to a completed Router '
        f'eval, with the Router\'s result. {len(rows)} traces from {n_evals} evals. Updated by '
        '[hermes](https://github.com/sangnt1552314/hermes) `support_tools/filter_llm_traces.py`.', '',
        '## Traces per model and robot', '', *table, '',
        '## Layout', '', '```',
        'traces.csv, traces.jsonl   one row per trace, with its eval\'s result for its side',
        'evals.csv                  one row per eval: the Router export row, and its trace_a / trace_b paths',
        '<robot>/<model>/<YYYY-MM-DD>_<HHMMSS>_ev-xxxxxxxx_<side>/   one trace; date and time are when its eval '
        'started (UTC+8), so both sides of an eval share them and the eval ID',
        '    eval.json              the eval\'s Router export row (both policies, winner, scores, evaluator)',
        '    summary.md, session.json, timeline.jsonl, calls.jsonl, transcript.jsonl   copied from the raw dataset',
        '```', '',
        '## How traces were matched to evals', '',
        '- `station`: the station\'s uploader knew the eval (the trace\'s session.json has its ID).',
        '- `time+task`: same robot, the model is the Router policy on side A or B, the eval started at most '
        '40 minutes before the trace\'s first LLM call, its result was submitted after that call, and its task '
        'is the trace\'s goal, word for word. '
        'Checked on 669 traces whose eval was known: all 669 matched the right eval and side.', '',
        'At most one trace is kept per eval side. Traces whose eval is not completed on the Router, offline '
        'evals and policy-server tests are left out, and so are traces not yet timed against the Client\'s '
        'recording (no run s or frame); those come in once their station uploads them again.', '',
        '`ambiguous` is true for a `time+task` match when another eval also fitted it (same robot, model and '
        'task, started within 40 minutes, not yet submitted), or another trace fitted the same eval side. It is matched to the '
        'latest eval that fitted, which may be the wrong one.', '',
        '## traces.csv columns', '',
        '`result` is won, lost or tie for this trace\'s side. `partial_success`, `confidence`, `difficulty`, '
        '`evaluator` and `feedback` are the evaluator\'s, from the Router. `policy` / `opponent` are the Router '
        'policies on this side and the other. `trace_start` is the first LLM call (station time). `path` is the '
        'trace folder here, `raw_path` the same trace in the raw dataset.', ''])


def main():
    p = argparse.ArgumentParser(description='Copy the LLM traces of completed Router evals into the filtered dataset.')
    p.add_argument('--dry-run', action='store_true', help='match and write the tables to ./filtered-preview only')
    args = p.parse_args()
    api = HfApi()
    evals = router_evals(os.environ['ROUTER_EXPORT_TOKEN'])
    revision = api.dataset_info(RAW).sha
    folders = raw_folders(api, revision)
    print(f'{len(folders)} raw traces, {len(evals)} completed Router evals')

    state = {'traces': {}, 'copied': {}, 'evals': {}}
    if api.repo_exists(FILTERED, repo_type='dataset'):
        if not api.dataset_info(FILTERED).private:
            sys.exit('the filtered dataset is public; refusing to write to it')
        try:
            state = json.loads(Path(hf_hub_download(FILTERED, 'state.json', repo_type='dataset')).read_text())
        except EntryNotFoundError:
            pass
    elif not args.dry_run:
        api.create_repo(FILTERED, repo_type='dataset', private=True)

    traces = state['traces']
    for folder in set(traces) - set(folders):
        del traces[folder]
    changed = [f for f, blobs in folders.items() if 'session.json' in blobs
               and ((traces.get(f) or {}).get('key') != [blobs.get('session.json'), blobs.get('transcript.jsonl')]
                    or 'aligned' not in traces[f])]
    with ThreadPoolExecutor(16) as pool:
        for f, info in zip(changed, pool.map(lambda f: read_trace(f, folders[f], revision), changed)):
            traces[f] = {'key': [folders[f].get('session.json'), folders[f].get('transcript.jsonl')], **info}
    print(f'{len(changed)} raw traces new or changed since the last run')

    matched = match(traces, evals)
    wanted = {f: trace_folder(evals[e], side, traces[f]['model']) for f, (e, side, *_) in matched.items()}
    rows = sorted((trace_row(traces[f], evals[e], side, how, amb, wanted[f], f)
                   for f, (e, side, how, amb) in matched.items()),
                  key=lambda r: (r['robot'], r['eval_time'], r['side']))
    by_eval = {}
    for r in rows:
        by_eval.setdefault(r['eval_id'], {})[r['side']] = r['path']
    eval_rows = [{**evals[e], 'trace_a': paths.get('A', ''), 'trace_b': paths.get('B', '')}
                 for e, paths in sorted(by_eval.items(), key=lambda kv: evals[kv[0]]['eval_time'])]
    print('matched:', ', '.join(f'{b} {n}' for b, n in sorted(Counter(r['robot'] for r in rows).items())),
          f'({len(rows)} traces, {len(by_eval)} evals);', dict(Counter(r['match'] for r in rows)),
          f"{sum(r['ambiguous'] for r in rows)} ambiguous")

    tables = {'traces.csv': to_csv(rows, TRACE_FIELDS),
              'traces.jsonl': ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows),
              'evals.csv': to_csv(eval_rows, list(eval_rows[0]) if eval_rows else ['evaluation_id']),
              'README.md': readme(rows, len(by_eval))}
    if args.dry_run:
        out = Path('filtered-preview')
        out.mkdir(exist_ok=True)
        for name, text in tables.items():
            (out / name).write_text(text, encoding='utf-8')
        print(f'dry run: tables written to {out.resolve()}; nothing copied or uploaded')
        return

    copied = state['copied']
    state.pop('evals', None)  # left by the earlier per-eval layout
    eval_text = {f: json.dumps(evals[matched[f][0]], ensure_ascii=False, indent=2) for f in wanted}

    def record(f):
        return {'path': wanted[f], 'blobs': folders[f], 'eval': hashlib.sha256(eval_text[f].encode()).hexdigest()}
    todo = [f for f in wanted if copied.get(f) != record(f)]
    targets = set(wanted.values())  # a raw trace renamed upstream keeps its path here: never delete one in use
    deletes = [CommitOperationDelete(copied[f]['path'] + '/', is_folder=True) for f in copied
               if (f not in wanted or copied[f]['path'] != wanted[f]) and copied[f]['path'] not in targets]
    for f in [f for f in copied if f not in wanted]:
        del copied[f]
    tables_hash = hashlib.sha256(json.dumps(tables, sort_keys=True).encode()).hexdigest()
    if not (todo or deletes) and state.get('tables') == tables_hash:
        print('nothing new')
        return

    def operations(f):
        """eval.json, and the raw trace files too unless only the eval's Router row changed."""
        ops = [CommitOperationAdd(f'{wanted[f]}/eval.json', eval_text[f].encode())]
        old = copied.get(f) or {}
        if old.get('path') != wanted[f] or old.get('blobs') != folders[f]:
            ops += [CommitOperationAdd(f'{wanted[f]}/{name}',
                                       hf_hub_download(RAW, f'{f}/{name}', repo_type='dataset', revision=revision))
                    for name in TRACE_FILES if name in folders[f]]
        return ops
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        with ThreadPoolExecutor(16) as pool:
            ops = [op for group in pool.map(operations, batch) for op in group]
        for f in batch:
            copied[f] = record(f)
        ops += deletes + [CommitOperationAdd('state.json', json.dumps(state).encode())]
        deletes = []
        api.create_commit(FILTERED, repo_type='dataset', operations=ops,
                          commit_message=f'Copy {len(batch)} trace(s)')
        print(f'copied {min(i + BATCH, len(todo))} of {len(todo)} trace(s)')
    state['tables'] = tables_hash
    ops = deletes + [CommitOperationAdd(n, t.encode()) for n, t in tables.items()]
    ops.append(CommitOperationAdd('state.json', json.dumps(state).encode()))
    api.create_commit(FILTERED, repo_type='dataset', operations=ops,
                      commit_message=f'Update tables: {len(rows)} traces, {len(by_eval)} evals')
    print(f'updated the filtered dataset: {len(rows)} traces, {len(by_eval)} evals')

if __name__ == '__main__':
    main()
