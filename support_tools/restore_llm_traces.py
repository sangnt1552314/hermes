#!/usr/bin/env python3
"""Put back what a later upload took out of traces in the raw dataset.

The Client deletes eval folders left untouched for 7 days. An uploader older than fe49850 then uploads the
trace again without its eval and timing (run s, frame), over the complete copy. This finds each trace whose
session.json lacks its eval or timing, looks back through the raw dataset's git history for the newest
version of that file that had more, and puts back:
  session.json     the current one, with each value it lacks taken from that version
  timeline.jsonl   each row (same call, attempt and time) filled in the same way
  summary.md       written again from those two, as the uploader writes it
  index rows       filled in with the eval's side, task, scene and outcome
It never deletes a file or replaces a value, so it is safe to repeat. The filter workflow runs it before
filtering. Settings as in filter_llm_traces.py; it prints only counts.

    python3 restore_llm_traces.py            # count what it would restore
    python3 restore_llm_traces.py --apply    # restore it
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

import filter_llm_traces as flt  # reads the settings
import upload_llm_traces as up

EMPTY = (None, '', [], {})
# git logs in with HF_TOKEN from the environment: never a saved login, and the token is not in its arguments.
LOGIN = ['-c', 'credential.helper=', '-c', 'credential.helper=!f() { echo username=hf; echo "password=$HF_TOKEN"; }; f']


class Blobs:
    """Reads many file versions through one `git cat-file --batch`."""
    def __init__(self, git_dir):
        self.p = subprocess.Popen(['git', '-C', git_dir, 'cat-file', '--batch'], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE)

    def read(self, rev, path):
        self.p.stdin.write(f'{rev}:{path}\n'.encode())
        self.p.stdin.flush()
        header = self.p.stdout.readline().split()
        if len(header) != 3:  # not there
            return b''
        data = self.p.stdout.read(int(header[2]))
        self.p.stdout.read(1)
        return data


def fill(now, then):
    """now, with each value it lacks taken from then (nested too); values now has are kept."""
    if isinstance(now, dict) and isinstance(then, dict):
        return {**now, **{k: fill(now[k], v) if k in now else v for k, v in then.items()}}
    return then if now in EMPTY and then not in EMPTY else now


def jsonl(data):
    return [json.loads(x) for x in data.decode('utf-8').splitlines() if x.strip()]


def index_row(row, s):
    ev = s.get('eval') or {}
    return fill(row, {'robot': s.get('robot_type'), 'station': s.get('station'), 'side': ev.get('side'),
                      'eval_id': ev.get('eval_id'), 'offline': ev.get('offline'), 'instruction': ev.get('instruction'),
                      'scene': ev.get('scene'),
                      'outcome': json.dumps(ev['outcome']) if ev.get('outcome') is not None else None})


def read_index(rev):
    with open(hf_hub_download(flt.RAW, 'index.jsonl', repo_type='dataset', revision=rev), encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def restore(git_dir, apply):
    git = lambda *a: subprocess.run(['git', '-C', git_dir, '-c', 'core.quotePath=false', *a], capture_output=True,
                                    text=True, check=True).stdout
    blobs = Blobs(git_dir)
    head = git('rev-parse', 'HEAD').strip()
    now = {f[:-13]: json.loads(blobs.read(head, f)) for f in git('ls-tree', '-r', '--name-only', head, 'traces/').splitlines()
           if f.endswith('/session.json')}
    todo = {f for f, s in now.items() if s.get('eval') in EMPTY or s.get('time_alignment') in EMPTY}
    found, commit = {}, None  # trace -> (commit, the newest earlier session.json that has more)
    for line in git('log', '--format=>%H', '--name-only', head, '--', 'traces/').splitlines():
        if line.startswith('>'):
            commit = line[1:]
        elif line.endswith('/session.json') and commit != head and (f := line[:-13]) in todo and f not in found:
            then = json.loads(blobs.read(commit, line) or 'null')
            if then and up.loses(now[f], then):
                found[f] = (commit, then)
    index = {r['path']: r for r in read_index(head)}
    key = lambda r: (r.get('call'), r.get('attempt'), r.get('request_unix'))
    ops, restored = [], {}
    for f, (c, then) in sorted(found.items()):
        s = fill(now[f], then)
        old = {key(r): r for r in jsonl(blobs.read(c, f'{f}/timeline.jsonl'))}
        tl = [fill(r, old.get(key(r), {})) for r in jsonl(blobs.read(head, f'{f}/timeline.jsonl'))]
        files = {'session.json': json.dumps(s, ensure_ascii=False, indent=2),
                 'timeline.jsonl': ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in tl)}
        if f in index:
            files['summary.md'] = up.summary_markdown(index_row(index[f], s), s, tl)
        ops += [CommitOperationAdd(f'{f}/{n}', d.encode()) for n, d in files.items()]
        restored[f] = s
    print(f'{len(todo)} traces lack their eval or timing; {len(restored)} had more in an earlier version: '
          f'{dict(Counter(s.get("robot_type") for s in restored.values()))}')
    if not apply or not ops:
        return
    api = HfApi()
    for i in range(0, len(ops), 900):
        api.create_commit(flt.RAW, repo_type='dataset', operations=ops[i:i + 900],
                          commit_message=f'Restore the eval and timing of {len(restored)} traces (part {i // 900 + 1})')
    for attempt in range(10):  # the index, as it is then: stations commit to it too
        rev = api.dataset_info(flt.RAW).sha
        rows = [index_row(r, restored[r['path']]) if r.get('path') in restored else r for r in read_index(rev)]
        with tempfile.TemporaryDirectory() as out:
            up.write_index(rows, Path(out))
            try:
                api.create_commit(flt.RAW, repo_type='dataset', parent_commit=rev,
                                  operations=[CommitOperationAdd(n, f'{out}/{n}') for n in up.INDEX_FILES],
                                  commit_message=f'Restore the index rows of {len(restored)} traces')
                break
            except HfHubHTTPError as e:
                if e.response.status_code not in (409, 412) or attempt == 9:
                    raise
        time.sleep(5)
    print(f'restored {len(restored)} traces')


def main():
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['git', *LOGIN, 'clone', '-q', '--bare', f'https://huggingface.co/datasets/{flt.RAW}', tmp],
                       check=True, env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'})
        restore(tmp, '--apply' in sys.argv)


if __name__ == '__main__':
    main()
