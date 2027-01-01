#!/usr/bin/env python3
"""Upload the LLM policies' reasoning traces to a private Hugging Face dataset repo.

Every LLM trial the Policy Server runs leaves, in its LLM log folder (agent-logs/, found by searching this folder):
  <log_id>.json                          the session record, with the Router run_id
  wire/<log_id>/trial-e0/calls.jsonl     every raw request/response (needs wire_capture: true)
  wire/<log_id>/blobs/                   the camera images sent to the LLM
  transcripts/<log_id>/trial-e0.jsonl    the conversation as the agent kept it

The run_id is the same one the Client uses for its recording folder
(robocolosseum-client/<evaluation_dir>/<eval_id>/<run_id>/), so each trace is matched to its eval,
side (A/B), task and model. The script also writes timeline.jsonl: one row per LLM call with its
reasoning, the tools it called and their arguments, and when it happened, both as wall-clock time
and as seconds into the run's recording, with the nearest recorded frame.

Repo layout (times are the station's local time):
  README.md                      what is where, traces per day and model, the latest traces
  index.csv, index.jsonl         one row per trace: time, model, side, eval, task, outcome, path
  traces/<YYYY-MM-DD>/<HHMMSS>_<model>_<side>_<eval>_<id>/
      summary.md                 readable overview and per-call timeline (reasoning, tools, frame)
      session.json               run, eval and model details; how times map to the recording
      timeline.jsonl             one row per LLM call: time, run seconds, frame, reasoning, tool calls
      calls.jsonl                raw request/response of every LLM call
      transcript.jsonl           the conversation as the agent kept it
      blobs/                     camera images sent to the LLM (--with-images only)
<eval> is ev-xxxxxxxx (Router eval) or off-xxxxxxxx (offline eval); both sides of an eval share it. <id> is the
start of the trace's log_id, so two stations never write the same folder (folders made before 2027-01-01 have none).

Nothing in the repo is ever removed or replaced with less. A trace keeps the folder it was first uploaded to, and
it goes up again only to add something (an eval outcome, say). If this station no longer has what the copy on
Hugging Face has (its eval recording was deleted to free the disk, for example), the copy there is kept.

Just run it once with any Python 3, with no options. It sets everything up and then runs by itself:
it installs the systemd user service hermes-trace-upload.service, makes it start at every boot (even
before anyone logs in), and starts it. The service uploads what is new, then checks again every 2
minutes, so traces go up shortly after each trial ends; a trace goes up again when its eval gets an
outcome later. Nothing already on Hugging Face is pushed again: at each start it reads the repo's
index.jsonl first. Running it again with no options is safe (it refreshes and restarts the service).

It finds what it needs by searching the folder it is in (put it in the folder holding the Policy Server and
the Client): the Policy Server's LLM log folders, the Client's eval folders (by their manifest.json), and
every Python environment with the Policy Server installed (a virtualenv there, or conda). Its log says what it
found. If something is elsewhere, set it up with --agent-logs, --eval-runs or --policy-venv: the service keeps
the options it was set up with (run it again with the same options to keep them).

It keeps itself up to date: at every start and every 6 hours it fetches the newest version from GitHub
(hermes master). If that differs from this file and starts (it must run with --help), it replaces this file,
keeps the old one as upload_llm_traces.py.prev, and restarts with it. A change to the capture hook applies from
the next Policy Server start. HERMES_UPDATE_URL= (empty) turns self-updating off.

    python upload_llm_traces.py              # set up and start the boot service (once is enough)
    python upload_llm_traces.py --service    # keep uploading in this terminal instead (Ctrl-C stops)
    python upload_llm_traces.py --uninstall-service
    python upload_llm_traces.py --once       # upload what is new, then exit
    python upload_llm_traces.py --dry-run    # show what would be uploaded
    python upload_llm_traces.py --once --run run_cac1dcf7... --with-images
    python upload_llm_traces.py --capture off    # stop wire capture and readable reasoning (--capture on again)

The Policy Server saves no raw LLM calls by itself (it builds its agents with wire_capture=False). This
script turns that on, without editing any Policy Server file: it puts hermes_capture.py and hermes_capture.pth
into each Python environment with the Policy Server (found as above; --policy-venv to choose). With them,
every LLM agent records its calls, and asks for readable reasoning: OpenAI reasoning summaries
(reasoning.summary=auto) and Anthropic summarized thinking (thinking.display=summarized). It applies from the
next Policy Server start. It is on unless turned off with --capture off, and the service puts the hook back
if an environment is rebuilt.

The first run creates hermes/ next to this script: hermes/venv (a virtualenv with huggingface_hub,
made once and reused), hermes/logs/ (one log per start) and hermes/uploads.json (what was uploaded
and where; --force uploads everything again). Only one copy runs at a time (hermes/upload.lock).

The Hugging Face token comes from the key service at http://tsang-key-network:9170/ ($HF_KEY_URL to
change it; it answers {"HF_TOKEN": ...}), else from $HF_TOKEN. It is never written to disk or logs.
The repo defaults to <token's user>/robocolosseum-llm-traces (--repo or $HF_TRACE_REPO to change).
It is created private; the script refuses to upload to a repo that is public.
"""
import argparse
import csv
import datetime as dt
import fcntl
import getpass
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HERMES = HERE / 'hermes'
VENV = HERMES / 'venv'
LOG_DIR = HERMES / 'logs'
STATE_FILE = HERMES / 'uploads.json'
KEY_URL = os.environ.get('HF_KEY_URL', 'http://tsang-key-network:9170/')
REQUIREMENTS = ['huggingface_hub>=1.0,<2']
DEFAULT_REPO_NAME = 'robocolosseum-llm-traces'
STATION = socket.gethostname()  # which station a trace came from
STAMP_VERSION = 3  # bump to make every station upload its traces again (3: restore robot and station in the index)
MAX_PER_COMMIT = 100  # traces per commit; the rest go up at the next checks
# It updates itself from here (hermes master); HERMES_UPDATE_URL= (empty) turns that off.
UPDATE_URL = os.environ.get('HERMES_UPDATE_URL', 'https://raw.githubusercontent.com/sangnt1552314/hermes/master/'
                                                 'support_tools/upload_llm_traces.py')
UPDATE_EVERY_S = 6 * 3600
# Provider keys that must never leave this machine; a staged trace containing one is not uploaded.
# A key stands on its own: not inside a longer token such as the base64 of encrypted reasoning.
SECRET = re.compile(r'(?<![A-Za-z0-9_+/=-])(sk-(?:or-|proj-|ant-)?[A-Za-z0-9_-]{20,200}|AIza[0-9A-Za-z_-]{30,60}'
                    r'|hf_[A-Za-z0-9]{30,60}|xai-[A-Za-z0-9]{30,120})(?![A-Za-z0-9_+/=-])')


def load_jsonl(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def iso(t):
    return dt.datetime.fromtimestamp(t).astimezone().isoformat(timespec='milliseconds') if t is not None else None


# ---------- finding the Policy Server and the Client on this station ----------
# Both write their files relative to the folder they were started in, and stations differ (repo names, uv or
# conda, custom log or eval folders). So nothing is assumed: the station folder (where this script is) is searched.

SKIP_DIRS = {'node_modules', '__pycache__', 'site-packages', 'hermes'}
REWALK_S = 15 * 60  # how often to search again, for folders that appear later
_found = {'at': 0.0, 'evals': set(), 'logs': set(), 'envs': set(), 'said': None}


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def is_eval_folder(folder):
    """A Client eval folder: its manifest.json lists the eval's runs."""
    m = read_json(folder / 'manifest.json')
    return isinstance(m, dict) and isinstance(m.get('assignment'), dict) and bool(m['assignment'].get('runs'))


def is_agent_logs(folder, subdirs, files):
    """A Policy Server LLM log folder: session records next to transcripts/ or wire/."""
    if not {'transcripts', 'wire'} & set(subdirs):
        return False
    for name in files:
        record = read_json(folder / name) if name.endswith('.json') else None
        if isinstance(record, dict) and 'robot_type' in record and 'model' in record:
            return True
    return False


def has_policy_server(env):
    """A Python environment (virtualenv or conda) with colosseum_policy_server installed."""
    return any(next(site.glob('colosseum_policy_server*'), None) for site in Path(env).glob('lib/python3*/site-packages'))


def scan_station(top, max_depth=5):
    """The Client's eval folders' parents, the Policy Server's LLM log folders and the Python environments with
    the Policy Server, under top. Skips hidden folders (not a hidden virtualenv such as .venv), and does not look
    inside what it finds (an eval folder's runs hold the camera images)."""
    evals, logs, envs = set(), set(), set()
    for folder, subdirs, files in os.walk(top):
        here = Path(folder)
        depth = len(here.relative_to(top).parts)
        if depth and 'manifest.json' in files and is_eval_folder(here):
            evals.add(here.parent)
        elif is_agent_logs(here, subdirs, files):
            logs.add(here)
        elif 'pyvenv.cfg' in files or 'conda-meta' in subdirs:
            if has_policy_server(here):
                envs.add(here)
        elif depth < max_depth:
            subdirs[:] = [d for d in subdirs if d not in SKIP_DIRS
                          and (not d.startswith('.') or (here / d / 'pyvenv.cfg').is_file())]
            continue
        subdirs[:] = []
    return evals, logs, envs


def conda_envs():
    """Conda environments with the Policy Server: from conda's own list of environments and the usual folders."""
    home, paths = Path.home(), set()
    registry = home / '.conda/environments.txt'
    if registry.is_file():
        paths |= {Path(line.strip()) for line in registry.read_text().splitlines() if line.strip()}
    for base in [home / b for b in ('miniconda3', 'anaconda3', 'miniforge3', 'mambaforge', 'micromamba')] + \
            [Path(b) for b in ('/opt/conda', '/opt/miniconda3', '/opt/anaconda3', '/opt/miniforge3')]:
        paths |= {base, *base.glob('envs/*')}
    return {p for p in paths if p.is_dir() and has_policy_server(p)}


def configured(key):
    """The folders a key in a Client or Policy Server config names (they may be outside the station folder)."""
    for config in HERE.glob('*/configs/*.yaml'):
        for value in re.findall(rf'^\s*{key}:\s*["\']?([^"\'#\s]+)', config.read_text(errors='ignore'), re.M):
            if (config.parent.parent / value).is_dir():
                yield config.parent.parent / value


def found():
    """What this station has, searched again every REWALK_S (new evals in known folders show at once)."""
    if time.time() - _found['at'] > REWALK_S:
        evals, logs, envs = scan_station(HERE)
        evals |= set(configured('evaluation_dir'))
        for folder in configured('log_dir'):  # only an LLM log folder (not the supervisor's own logs)
            logs |= scan_station(folder, max_depth=0)[1]
        _found.update(at=time.time(), evals={p.resolve() for p in evals}, logs={p.resolve() for p in logs},
                      envs={p.resolve() for p in envs | conda_envs()})
    return _found


def eval_dirs(args):
    return [Path(p) for p in args.eval_runs] if args.eval_runs else sorted(found()['evals'])


def agent_log_dirs(args):
    return [Path(p) for p in args.agent_logs] if args.agent_logs else sorted(found()['logs'])


def policy_envs(args):
    return [Path(p) for p in args.policy_venv] if args.policy_venv else sorted(found()['envs'])


def eval_index(eval_root):
    """run_id -> details of the eval it belongs to, from every eval folder's manifest.json."""
    runs = {}
    for manifest in sorted(Path(eval_root).glob('*/manifest.json')):
        try:
            m = json.loads(manifest.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        a = m.get('assignment') or {}
        task = a.get('task') or {}
        offline = {}
        if (manifest.parent / 'offline.json').exists():
            try:
                offline = json.loads((manifest.parent / 'offline.json').read_text()).get('policies') or {}
            except (OSError, json.JSONDecodeError):
                pass
        for r in a.get('runs') or []:
            runs[r['id']] = {
                'eval_id': a.get('id') or manifest.parent.name, 'side': r.get('side'),
                'offline': bool(a.get('offline')), 'instruction': task.get('instruction'),
                'scene': a.get('scene'), 'evaluator': a.get('evaluator'), 'institution': a.get('institution'),
                'max_steps': task.get('max_steps'), 'outcome': (m.get('outcomes') or {}).get(r['id']),
                'eval_result': a.get('result'), 'discarded': m.get('discarded'),
                'discard_reason': m.get('discard_reason'), 'uploaded_to_router': m.get('uploaded'),
                'offline_policy': (offline.get(r['id']) or {}).get('name'),
                'run_dir': str(manifest.parent / r['id']),
            }
    return runs


def time_alignment(run_dir):
    """Map wall-clock time onto the recording's clock.

    Frames carry captured_monotonic_s (the machine's monotonic clock, which the Policy Server shares)
    and seconds since the recording started. Each frame image's file time is a little after its
    capture, so the smallest (file time - capture time) over all frames estimates wall - monotonic.
    """
    run_dir = Path(run_dir)
    frames_path = run_dir / 'frames.jsonl'
    if not frames_path.exists():
        return None
    frames = [(f['frame'], f['seconds'], f['captured_monotonic_s']) for f in load_jsonl(frames_path)
              if {'frame', 'seconds', 'captured_monotonic_s'} <= set(f)]
    if not frames:
        return None
    start_mono = frames[0][2] - frames[0][1]
    offsets = []
    for cam in ('head_image', 'left_image', 'right_image'):
        if (run_dir / cam).is_dir():
            for frame, _, mono in frames:
                p = run_dir / cam / f'{frame:06d}.png'
                if p.exists():
                    offsets.append(p.stat().st_mtime - mono)
            break
    if offsets:
        offset, method = min(offsets), 'frame image file times (within ~0.1 s)'
    else:  # no images kept: frames.jsonl is written last, just after the final frame
        offset, method = frames_path.stat().st_mtime - frames[-1][2], 'frames.jsonl file time (rougher, ~1 s)'
    return {'wall_minus_monotonic_s': offset, 'recording_start_unix': start_mono + offset,
            'recording_start': iso(start_mono + offset), 'method': method,
            'frames': [(f, s) for f, s, _ in frames]}


def nearest_frame(frames, seconds):
    if not frames or seconds is None or seconds < frames[0][1] or seconds > frames[-1][1] + 1.0:
        return None
    lo, hi = 0, len(frames) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if frames[mid][1] < seconds:
            lo = mid + 1
        else:
            hi = mid
    best = min((i for i in (lo - 1, lo) if 0 <= i < len(frames)), key=lambda i: abs(frames[i][1] - seconds))
    return frames[best][0]


# ---------- reading one LLM call ----------

def parse_args_json(text):
    if isinstance(text, str):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return text


def extract(response):
    """Reasoning, reply text and tool calls from one raw response, whatever the provider's wire."""
    out = {'reasoning': None, 'reasoning_encrypted': False, 'text': None, 'tool_calls': [], 'usage': None}
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except json.JSONDecodeError:
            out['text'] = response[:2000]
            return out
    if not isinstance(response, dict):
        return out
    reasoning, text = [], []
    out['usage'] = response.get('usage')
    # OpenAI Responses (GPT): output items
    for item in response.get('output') or []:
        kind = item.get('type')
        if kind == 'reasoning':
            for s in item.get('summary') or []:
                if isinstance(s, dict) and s.get('text'):
                    reasoning.append(s['text'])
            for c in item.get('content') or []:
                if isinstance(c, dict) and c.get('text'):
                    reasoning.append(c['text'])
            if item.get('encrypted_content'):
                out['reasoning_encrypted'] = True
        elif kind == 'function_call':
            out['tool_calls'].append({'name': item.get('name'), 'arguments': parse_args_json(item.get('arguments'))})
        elif kind == 'message':
            for c in item.get('content') or []:
                if isinstance(c, dict) and c.get('text'):
                    text.append(c['text'])
    # Chat Completions (Qwen, Kimi, DeepSeek, Grok, Gemini): choices[0].message
    for choice in (response.get('choices') or [])[:1]:
        msg = choice.get('message') or {}
        r = msg.get('reasoning_content') or msg.get('reasoning')
        if isinstance(r, str) and r:
            reasoning.append(r)
        elif isinstance(msg.get('reasoning_details'), list):
            for d in msg['reasoning_details']:
                if isinstance(d, dict) and d.get('text'):
                    reasoning.append(d['text'])
                elif isinstance(d, dict) and d.get('type') == 'reasoning.encrypted':
                    out['reasoning_encrypted'] = True
        if isinstance(msg.get('content'), str) and msg['content']:
            text.append(msg['content'])
        for tc in msg.get('tool_calls') or []:
            fn = tc.get('function') or {}
            out['tool_calls'].append({'name': fn.get('name'), 'arguments': parse_args_json(fn.get('arguments'))})
    # Anthropic Messages (Claude): content blocks
    if response.get('type') == 'message' and isinstance(response.get('content'), list):
        for b in response['content']:
            kind = b.get('type')
            if kind == 'thinking' and b.get('thinking'):
                reasoning.append(b['thinking'])
            elif kind == 'redacted_thinking' or (kind == 'thinking' and b.get('signature')):
                out['reasoning_encrypted'] = True  # thinking omitted: only its signature came back
            elif kind == 'text' and b.get('text'):
                text.append(b['text'])
            elif kind == 'tool_use':
                out['tool_calls'].append({'name': b.get('name'), 'arguments': b.get('input')})
    # Gemini through the Antigravity CLI (agy -p): its final reply and structured output
    if 'conversation_id' in response and isinstance(response.get('response'), str):
        text.append(response['response'])
        if response.get('structured_output') is not None:
            out['tool_calls'].append({'name': 'structured_output', 'arguments': response['structured_output']})
    out['reasoning'] = '\n\n'.join(reasoning) or None
    out['text'] = '\n\n'.join(text) or None
    return out


def timeline(calls, align):
    rows = []
    for c in calls:
        t = c.get('t')
        done = t + c['duration_s'] if t is not None and c.get('duration_s') is not None else None
        row = {'call': c.get('call'), 'attempt': c.get('attempt'), 'status': c.get('status'),
               'error': c.get('error'), 'request_unix': t, 'request_time': iso(t),
               'duration_s': c.get('duration_s'), 'response_time': iso(done)}
        if align:
            base = align['recording_start_unix']
            row['request_run_s'] = round(t - base, 3) if t is not None else None
            row['response_run_s'] = round(done - base, 3) if done is not None else None
            # Its actions start after the reply arrives.
            row['frame_at_response'] = nearest_frame(align['frames'], row['response_run_s'])
        row.update(extract(c.get('response')))
        rows.append(row)
    return rows


# ---------- staging one trace ----------

def short_id(eval_id):
    """ev_offline_f416711d... -> off-f416711d, ev_68c4b1bb... -> ev-68c4b1bb."""
    if not eval_id:
        return 'no-eval'
    hexpart = eval_id.split('_')[-1][:8]
    return ('off-' if eval_id.startswith('ev_offline_') else 'ev-') + hexpart


def trace_start(meta_path, calls):
    """When the trace began: its first LLM request, else when the session record was written. Stable, so
    the trace keeps one folder however often it is uploaded again."""
    times = [c['t'] for c in calls if isinstance(c.get('t'), (int, float))]
    return min(times) if times else meta_path.stat().st_mtime


def md_cell(text, limit=None):
    text = '' if text is None else str(text)
    if limit and len(text) > limit:
        text = text[:limit].rstrip() + '…'
    return text.replace('|', '\\|').replace('\r', ' ').replace('\n', '<br>')


def tool_summary(tool_calls):
    parts = []
    for tc in tool_calls:
        args = tc.get('arguments')
        note = args.get('note') if isinstance(args, dict) else None
        parts.append(f"**{tc.get('name')}**" + (f': {note}' if note else ''))
    return '<br>'.join(md_cell(p) for p in parts)


def summary_markdown(row, session, tl):
    ev = session.get('eval') or {}
    lines = [f"# {row['model']} · side {row['side'] or '-'} · {row['start_time'][:19].replace('T', ' ')}", '',
             '| | |', '|---|---|',
             f"| Task | {md_cell(row['instruction'])} |",
             f"| Model | {md_cell(row['model'])} |",
             f"| Eval | {md_cell(row['eval_id'])} (side {row['side'] or '-'}{', offline' if row['offline'] else ''}) |",
             f"| Run | {row['run_id']} |",
             f"| Scene | {md_cell(ev.get('scene'))} |",
             f"| Outcome | {md_cell(json.dumps(ev.get('outcome')) if ev.get('outcome') is not None else 'not recorded')} |",
             f"| Stop | {md_cell(session.get('stop_reason'))} at step {session.get('stop_step')}: {md_cell(session.get('stop_detail'), 300)} |",
             f"| LLM calls | {row['llm_calls']} ({row['readable_reasoning_calls']} with readable reasoning) |",
             f"| Recording start | {md_cell((session.get('time_alignment') or {}).get('recording_start') or 'no local recording')} |",
             '', '## Timeline', '',
             '`run s` is seconds into the run\'s recording when the reply arrived; its actions start then, '
             'from about frame `frame`.', '',
             '| # | reply at | run s | frame | tools (with the model\'s note) | reasoning |',
             '|---|---|---|---|---|---|']
    for r in tl:
        when = (r.get('response_time') or r.get('request_time') or '')[11:23]
        status = '' if r.get('status') in (200, None) else f" (HTTP {r.get('status')})"
        reasoning = r['reasoning'] or ('_encrypted_' if r['reasoning_encrypted'] else '')
        lines.append(f"| {r.get('call')}{status} | {when} | {r.get('response_run_s', '')} | {r.get('frame_at_response') or ''} "
                     f"| {tool_summary(r['tool_calls'])} | {md_cell(reasoning, 600)} |")
    lines += ['', 'Files: `session.json` (all details), `timeline.jsonl` (this table, untruncated), '
              '`calls.jsonl` (raw requests and responses), `transcript.jsonl` (the agent\'s conversation).', '']
    return '\n'.join(lines)


def stage_trace(meta_path, logs, runs, with_images, dest, known_path=None):
    """Copy one trace into dest/traces/<date>/<time>_<model>_<side>_<eval>_<id>/; returns (index row, stamp),
    or None when it has nothing to upload."""
    log_id = meta_path.stem
    meta = json.loads(meta_path.read_text())
    run_id = meta.get('run_id')
    md = meta.get('metadata') or {}
    wire = logs / md['wire_capture'] if md.get('wire_capture') else None
    transcript = logs / md['transcript'] if md.get('transcript') else None
    wire = wire if wire and wire.exists() else None
    transcript = transcript if transcript and transcript.exists() else None
    if not run_id or not (wire or transcript):
        return None
    ev = runs.get(run_id)
    align = time_alignment(ev['run_dir']) if ev else None
    calls = load_jsonl(wire) if wire else []
    tl = timeline(calls, align)
    model = meta.get('model') or {}
    name = model.get('name') or 'unknown-model'
    start = trace_start(meta_path, calls)
    local = dt.datetime.fromtimestamp(start)
    # A trace keeps the folder it was first uploaded to (nothing is moved or deleted); a new one is named with its
    # log_id too, so traces from two stations never share a folder.
    rel = known_path or (f"traces/{local:%Y-%m-%d}/{local:%H%M%S}_{name}_{(ev or {}).get('side') or 'x'}"
                         f"_{short_id((ev or {}).get('eval_id'))}_{log_id[:8]}")
    folder = dest / rel
    folder.mkdir(parents=True, exist_ok=True)
    ev_public = {k: v for k, v in ev.items() if k != 'run_dir'} if ev else None
    session = {
        'log_id': log_id, 'run_id': run_id, 'start_time': iso(start), 'station': STATION, 'model': model,
        'api_base_url': meta.get('api_base_url'), 'robot_type': meta.get('robot_type'),
        'stop_reason': meta.get('stop_reason'), 'stop_step': meta.get('stop_step'),
        'stop_detail': meta.get('stop_detail'), 'hindsight': md.get('hindsight'), 'llm_usage': md.get('llm_usage'),
        'eval': ev_public,
        'time_alignment': {k: v for k, v in align.items() if k != 'frames'} if align else None,
        'llm_calls': len(tl), 'calls_with_readable_reasoning': sum(1 for r in tl if r['reasoning']),
        'calls_with_encrypted_reasoning_only': sum(1 for r in tl if r['reasoning_encrypted'] and not r['reasoning']),
        'has_wire_capture': bool(wire),
    }
    row = {'start_time': iso(start), 'date': f'{local:%Y-%m-%d}', 'model': name, 'robot': meta.get('robot_type'),
           'station': STATION,
           'side': (ev or {}).get('side'), 'eval_id': (ev or {}).get('eval_id'), 'offline': (ev or {}).get('offline'),
           'instruction': (ev or {}).get('instruction'), 'scene': (ev or {}).get('scene'),
           'outcome': json.dumps((ev or {}).get('outcome')) if (ev or {}).get('outcome') is not None else None,
           'stop_reason': meta.get('stop_reason'), 'llm_calls': len(tl),
           'readable_reasoning_calls': session['calls_with_readable_reasoning'],
           'path': rel, 'run_id': run_id, 'log_id': log_id}
    (folder / 'session.json').write_text(json.dumps(session, ensure_ascii=False, indent=2))
    with open(folder / 'timeline.jsonl', 'w', encoding='utf-8') as f:
        for r in tl:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    (folder / 'summary.md').write_text(summary_markdown(row, session, tl), encoding='utf-8')
    if wire:
        shutil.copy2(wire, folder / 'calls.jsonl')
        blobs = wire.parent.parent / 'blobs'
        if with_images and blobs.is_dir():
            shutil.copytree(blobs, folder / 'blobs')
    if transcript:
        shutil.copy2(transcript, folder / 'transcript.jsonl')
    for p in folder.rglob('*'):
        if p.suffix in ('.json', '.jsonl', '.md') and SECRET.search(p.read_text(encoding='utf-8', errors='ignore')):
            shutil.rmtree(folder)
            raise ValueError(f'{log_id}: looks like it contains an API key; not uploaded')
    # What decides whether it must go up again: the session record, the eval details (an outcome is
    # often added after the trial), whether the recording could be aligned, and images.
    stamp = hashlib.sha256(json.dumps([meta_path.stat().st_mtime, ev_public, bool(align), with_images, STAMP_VERSION],
                                      sort_keys=True, default=str).encode()).hexdigest()[:16]
    return row, stamp


# ---------- the repo's index and README ----------

INDEX_FILES = ('index.jsonl', 'index.csv', 'README.md')
INDEX_FIELDS = ['start_time', 'date', 'model', 'robot', 'station', 'side', 'eval_id', 'offline', 'instruction', 'scene', 'outcome',
                'stop_reason', 'llm_calls', 'readable_reasoning_calls', 'path', 'run_id', 'log_id']


def write_index(rows, dest):
    rows = sorted(rows, key=lambda r: r.get('start_time') or '')
    # Fields this version does not know (from a newer version on another station) are kept, not dropped.
    extra = sorted({k for r in rows for k in r} - {*INDEX_FIELDS, 'upload_stamp'})
    with open(dest / 'index.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps({k: r.get(k) for k in [*INDEX_FIELDS, *extra, 'upload_stamp']}, ensure_ascii=False) + '\n')
    with open(dest / 'index.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS + extra, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    by_date = {}
    for r in rows:
        by_date.setdefault(r['date'], {}).setdefault(r['model'], 0)
        by_date[r['date']][r['model']] += 1
    models = sorted({r['model'] for r in rows})
    tz = dt.datetime.now().astimezone().strftime('%Z (UTC%z)')
    readme = ['---', 'configs:', '- config_name: index', '  data_files: index.csv', '---', '',
              '# RoboColosseum LLM reasoning traces', '',
              f'Uploaded by upload_llm_traces.py from the eval stations. {len(rows)} traces, last update '
              f'{dt.datetime.now().astimezone().isoformat(timespec="seconds")}. Times are station time, {tz}.', '',
              '## Layout', '', '```',
              'index.csv / index.jsonl          one row per trace: time, model, robot, station, side, eval, task, outcome, path',
              'traces/<date>/<HHMMSS>_<model>_<side>_<eval>_<id>/   (<id>: start of the log_id; not on older folders)',
              '    summary.md                    readable overview and per-call timeline (reasoning, tools, frame)',
              '    session.json                  run, eval and model details; how times map to the recording',
              '    timeline.jsonl                one row per LLM call: time, run seconds, frame, reasoning, tool calls',
              '    calls.jsonl                   raw request/response of every LLM call',
              '    transcript.jsonl              the conversation as the agent kept it',
              '```', '',
              '`<eval>` is `ev-xxxxxxxx` (Router eval) or `off-xxxxxxxx` (offline test eval); the two sides of one '
              'eval share it. `run_id` matches the Client recording folder `<evaluation_dir>/<eval_id>/<run_id>/`.', '',
              '## Traces per day', '',
              '| date | ' + ' | '.join(models) + ' | total |', '|---|' + '---|' * (len(models) + 1)]
    for date in sorted(by_date, reverse=True):
        counts = by_date[date]
        readme.append(f'| {date} | ' + ' | '.join(str(counts.get(m, '')) for m in models)
                      + f' | {sum(counts.values())} |')
    readme += ['', '## Latest traces', '', '| time | model | robot | side | task | path |', '|---|---|---|---|---|---|']
    for r in rows[::-1][:30]:
        readme.append(f"| {r['start_time'][:19].replace('T', ' ')} | {r['model']} | {r.get('robot') or '-'} | {r['side'] or '-'} "
                      f"| {md_cell(r['instruction'], 60)} | [{r['path']}]({r['path']}/summary.md) |")
    (dest / 'README.md').write_text('\n'.join(readme) + '\n', encoding='utf-8')


# ---------- hermes/: its own virtualenv and logs ----------

def venv_python():
    return VENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def bootstrap():
    """Re-run this script inside hermes/venv, creating it (with huggingface_hub) when it is not ready."""
    py = ensure_venv()  # also inside it: a new version of this script may need more
    if Path(sys.prefix).resolve() != VENV.resolve():
        os.execv(str(py), [str(py), str(Path(__file__).resolve()), *sys.argv[1:]])


def ensure_venv():
    """hermes/venv with huggingface_hub, made when missing or broken. Returns its python."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    py, marker, wanted = venv_python(), VENV / 'hermes-requirements.txt', '\n'.join(REQUIREMENTS) + '\n'
    ready = py.exists() and subprocess.run([str(py), '-c', 'import huggingface_hub'],
                                           capture_output=True).returncode == 0
    if ready and not marker.exists():
        marker.write_text(wanted)  # made before the requirements were recorded: it has them
    if not ready or marker.read_text() != wanted:
        with open(LOG_DIR / 'setup.log', 'a') as log:
            log.write(f'\n=== {dt.datetime.now().isoformat(timespec="seconds")} setting up {VENV}\n')
            log.flush()
            print(f'Setting up {VENV} (first run only; details in {LOG_DIR / "setup.log"})...', flush=True)
            steps = ([] if py.exists() else [[sys.executable, '-m', 'venv', str(VENV)]]) + [
                [str(py), '-m', 'pip', 'install', '--upgrade', 'pip'],
                [str(py), '-m', 'pip', 'install', *REQUIREMENTS]]
            for cmd in steps:
                log.write('$ ' + ' '.join(cmd) + '\n')
                log.flush()
                if subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode != 0:
                    sys.exit(f'Setup failed at: {" ".join(cmd)}\nSee {LOG_DIR / "setup.log"}. Remove {VENV} '
                             f'to start again (on Ubuntu, a missing venv module is: sudo apt install python3-venv).')
        marker.write_text(wanted)
        print('Setup done.', flush=True)
    return py


# ---------- wire capture and reasoning summaries in the Policy Server ----------
# The Policy Server builds its LLM agents with wire_capture=False and asks for no readable reasoning. This
# puts a startup hook into its virtualenv instead of editing its files, so its git checkout stays clean.

CAPTURE_FILE = HERMES / 'capture'   # 'on' or 'off'; on when missing
HOOK = 'hermes_capture'
HOOK_SOURCE = r'''"""Wire capture and readable reasoning for the Colosseum Policy Server's LLM agents.

Written by hermes upload_llm_traces.py (--capture on); --capture off removes it and hermes_capture.pth.
It changes no Policy Server file. Once the Policy Server loads its inspect_agent backend, every LLM agent:
  - records each LLM request and response to agent-logs/wire/<log_id>/trial-e0/calls.jsonl;
  - asks for readable reasoning: OpenAI reasoning.summary=auto, Anthropic thinking.display=summarized.
    If the provider refuses it (an OpenAI organization that is not verified), it asks again without it.
It prints nothing at startup. HERMES_CAPTURE=0 turns it off for one process.
"""
import functools
import importlib.abc
import os
import sys

TARGET = 'colosseum_policy_server.backends.inspect_agent'
# endpoint -> (request field, key, value, text of a 400 that refuses it)
READABLE = {'/responses': ('reasoning', 'summary', 'auto', 'reasoning.summary'),
            '/messages': ('thinking', 'display', 'summarized', 'display')}
REFUSED = set()  # endpoints whose provider refused it: not asked again until the Policy Server restarts


def log(message):
    print(f'[hermes] {message}', file=sys.stderr, flush=True)


def ask_for_reasoning(http):
    """Make each request of this client ask for readable reasoning, where it already reasons."""
    post = http.post

    def hermes_post(url, *args, **kwargs):
        body, ask = kwargs.get('json'), READABLE.get(str(url))
        part = body.get(ask[0]) if ask and str(url) not in REFUSED and isinstance(body, dict) else None
        # An OpenAI reasoning effort other than none, or Anthropic adaptive thinking.
        if (not isinstance(part, dict) or ask[1] in part or part.get('effort') == 'none'
                or part.get('type', 'adaptive') != 'adaptive'):
            return post(url, *args, **kwargs)
        part[ask[1]] = ask[2]
        response = post(url, *args, **kwargs)
        if response.status_code == 400 and ask[3] in response.text:
            REFUSED.add(str(url))
            del part[ask[1]]
            log(f'the provider refused {ask[0]}.{ask[1]}={ask[2]}; asking without it from now on')
            response = post(url, *args, **kwargs)
        return response

    http.post = hermes_post


def patch_agent_class():
    from inspect_robots_agent import LLMAgentPolicy
    init = LLMAgentPolicy.__init__
    if getattr(init, 'hermes', False):
        return

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        if len(args) < 5:  # wire_capture is the fifth parameter; the Policy Server passes it by name
            kwargs['wire_capture'] = True
        init(self, *args, **kwargs)
        http = getattr(getattr(self, '_client', None), '_http', None)
        if http is not None:
            try:
                ask_for_reasoning(http)
            except Exception as e:
                log(f'cannot ask for readable reasoning: {type(e).__name__}: {e}')

    __init__.hermes = True
    LLMAgentPolicy.__init__ = __init__


def patch_backend(module):
    backend = module.InspectAgentBackend
    start = backend.start_session

    @functools.wraps(start)
    async def start_session(self, *args, **kwargs):
        try:
            patch_agent_class()
        except Exception as e:
            log(f'cannot turn on wire capture: {type(e).__name__}: {e}')
        await start(self, *args, **kwargs)
        capture = getattr(self.agent, '_capture', None)
        if capture is not None and not getattr(capture, 'began', False):
            # The Policy Server never starts the capture; its end_session closes it and records the file.
            try:
                self.agent.on_trial_start('trial', 0, str(self.log_dir), self.log_id)
            except Exception as e:
                log(f'cannot start wire capture: {type(e).__name__}: {e}')

    backend.start_session = start_session
    log('wire capture and readable reasoning on for LLM agents (hermes_capture)')


class Loader(importlib.abc.Loader):
    """The backend module's own loader, then the patch."""
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        try:
            patch_backend(module)
        except Exception as e:
            log(f'cannot patch {TARGET}: {type(e).__name__}: {e}')

    def __getattr__(self, name):
        return getattr(self.inner, name)


class Finder(importlib.abc.MetaPathFinder):
    """Waits for the Policy Server to import its inspect_agent backend; nothing else is touched."""
    def find_spec(self, name, path=None, target=None):
        if name != TARGET:
            return None
        for finder in sys.meta_path:
            spec = finder.find_spec(name, path, target) if finder is not self and hasattr(finder, 'find_spec') else None
            if spec is not None and spec.loader is not None:
                spec.loader = Loader(spec.loader)
                return spec
        return None


try:
    if os.environ.get('HERMES_CAPTURE', '1') != '0' and TARGET not in sys.modules:
        sys.meta_path.insert(0, Finder())
except Exception:
    pass
'''


def capture_wanted():
    try:
        return CAPTURE_FILE.read_text().strip() != 'off'
    except OSError:
        return True


def sync_capture_hook(venv, on):
    """Put the hook into (on) or take it out of (off) the Policy Server's virtualenv.
    Returns True if that changed anything, False if not, None if there is no such virtualenv."""
    sites = sorted(Path(venv).glob('lib/python3*/site-packages'))
    if not sites:
        return None
    changed = False
    for site in sites:
        module, pth = site / f'{HOOK}.py', site / f'{HOOK}.pth'
        if on:
            for path, text in ((module, HOOK_SOURCE), (pth, f'import {HOOK}\n')):  # module first, then .pth
                if not path.exists() or path.read_text() != text:
                    path.write_text(text)
                    changed = True
        else:
            for path in (pth, module):
                if path.exists():
                    path.unlink()
                    changed = True
    return changed


def set_capture(envs, on):
    """Remember the choice (the service keeps it) and apply it now to each Python environment with the Policy Server."""
    HERMES.mkdir(parents=True, exist_ok=True)
    CAPTURE_FILE.write_text('on\n' if on else 'off\n')
    word = 'on' if on else 'off'
    if not envs:
        print(f'Wire capture and readable reasoning: {word}, but no Python environment with the Policy Server was found '
              '(searched this folder and conda)' + ('; pass --policy-venv' if on else ''))
    for env in envs:
        try:
            changed = sync_capture_hook(env, on)
        except OSError as e:
            print(f'WARNING: cannot change {env}: {e}')
            continue
        print(f'Wire capture and readable reasoning: {word} in {env}'
              + ('. It applies from the next Policy Server start.' if changed else ' (already).'))


# ---------- start at every boot: a systemd user service ----------

SERVICE = 'hermes-trace-upload.service'
SERVICE_FILE = Path.home() / '.config/systemd/user' / SERVICE


def service_options(cli):
    """The options the boot service keeps: paths (made absolute) and settings given at setup."""
    out = []
    for flag, values in (('--agent-logs', cli.agent_logs), ('--eval-runs', cli.eval_runs), ('--policy-venv', cli.policy_venv)):
        for value in values or []:
            out += [flag, str(Path(value).resolve())]
    out += ['--repo', cli.repo] if cli.repo else []
    out += ['--interval', str(cli.interval)] if cli.interval != 120 else []
    return out + [f for f, on in (('--with-images', cli.with_images),
                                  ('--include-without-capture', cli.include_without_capture)) if on]


def service_unit(python, options=()):
    script = Path(__file__).resolve()
    return f"""[Unit]
Description=Hermes: upload RoboColosseum LLM reasoning traces to Hugging Face
Documentation=file://{script}
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory={script.parent}
# Written by upload_llm_traces.py; running it again with no options rewrites this file.
# The script builds or reuses hermes/venv and re-runs itself inside it.
ExecStart={python} {script} --service{''.join(' ' + shlex.quote(o) for o in options)}
Environment=PYTHONUNBUFFERED=1
Restart=always
RestartSec=60
KillSignal=SIGINT
TimeoutStopSec=60

[Install]
WantedBy=default.target
"""


def systemctl(*args, check=True):
    r = subprocess.run(['systemctl', '--user', *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"systemctl --user {' '.join(args)}: {(r.stderr or r.stdout).strip()}")
    return r


def systemd_available():
    return bool(shutil.which('systemctl')) and systemctl('show-environment', check=False).returncode == 0


def install_service(options=()):
    """Install (or refresh) the user service, make it start at boot without a login, and (re)start it."""
    ensure_venv()
    unit = service_unit(sys.executable, options)
    changed = not SERVICE_FILE.exists() or SERVICE_FILE.read_text() != unit
    if changed:
        SERVICE_FILE.parent.mkdir(parents=True, exist_ok=True)
        SERVICE_FILE.write_text(unit)
        print(f'Wrote {SERVICE_FILE}')
    systemctl('daemon-reload')
    systemctl('enable', SERVICE)
    user = os.environ.get('USER') or getpass.getuser()
    linger = subprocess.run(['loginctl', 'show-user', user, '-p', 'Linger'], capture_output=True, text=True)
    if 'Linger=yes' not in linger.stdout:
        r = subprocess.run(['loginctl', 'enable-linger', user], capture_output=True, text=True)
        if r.returncode != 0:
            print(f'WARNING: could not let it start before login ({(r.stderr or r.stdout).strip()}); it will start '
                  f'when {user} logs in. To start it at boot without a login: sudo loginctl enable-linger {user}')
    systemctl('restart', SERVICE)  # also when only the script changed: the service runs the new code
    time.sleep(3)
    state = systemctl('is-active', SERVICE, check=False).stdout.strip()
    print(f'{SERVICE} is {state}; it starts at every boot and uploads new traces every 2 minutes.')
    print(f'  logs:   {LOG_DIR}/upload-*.log  (or: journalctl --user -u {SERVICE} -f)')
    print(f'  status: systemctl --user status {SERVICE}')
    print(f'  stop:   systemctl --user stop {SERVICE}   remove: python {Path(__file__).name} --uninstall-service')
    if state != 'active':
        sys.exit(f'It is not running; see: journalctl --user -u {SERVICE} -n 50')


def uninstall_service():
    systemctl('disable', '--now', SERVICE, check=False)
    SERVICE_FILE.unlink(missing_ok=True)
    systemctl('daemon-reload', check=False)
    print(f'Removed {SERVICE}: it no longer starts at boot. Uploads already made stay on Hugging Face.')


class Tee:
    """Write everything printed to the console and to this run's log file."""
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, data):
        self.stream.write(data)
        self.log.write(data)
        self.log.flush()

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):  # isatty, fileno, encoding...: as the console stream (progress bars ask)
        return getattr(self.stream, name)


def self_update():
    """Replace this script with the version at UPDATE_URL when it differs and passes a check. True if replaced."""
    import urllib.request
    me = Path(__file__).resolve()
    try:
        with urllib.request.urlopen(UPDATE_URL, timeout=30) as r:
            new = r.read()
    except Exception as e:
        print(f'{dt.datetime.now():%H:%M:%S}  WARNING: cannot check for a new version: {type(e).__name__}: {e}')
        return False
    if new == me.read_bytes():
        return False
    candidate = me.with_name(me.name + '.new')
    candidate.write_bytes(new)
    check = subprocess.run([sys.executable, str(candidate), '--help'], capture_output=True, text=True, timeout=120)
    if check.returncode != 0 or 'usage:' not in check.stdout:  # it must at least load and read its options
        print(f'{dt.datetime.now():%H:%M:%S}  WARNING: the new version at {UPDATE_URL} fails to start; keeping this one')
        candidate.unlink(missing_ok=True)
        return False
    shutil.copy2(me, me.with_name(me.name + '.prev'))
    os.replace(candidate, me)
    print(f'{dt.datetime.now():%H:%M:%S}  Updated {me.name} to the new version (previous one kept as {me.name}.prev); '
          'restarting with it')
    return True


def start_log():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f'upload-{dt.datetime.now().strftime("%Y%m%d-%H%M%S")}.log'
    log = open(path, 'a', encoding='utf-8')
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    print(f'{dt.datetime.now().isoformat(timespec="seconds")}  {" ".join(sys.argv)}  (log: {path})')


def hf_token():
    """The Hugging Face token from the key service, else $HF_TOKEN. Never printed or stored."""
    import urllib.request
    try:
        with urllib.request.urlopen(KEY_URL, timeout=15) as r:
            token = (json.loads(r.read()).get('HF_TOKEN') or '').strip()
        if token:
            print(f'Hugging Face token: from {KEY_URL}')
            return token
        print(f'WARNING: {KEY_URL} answered without an HF_TOKEN')
    except Exception as e:
        print(f'WARNING: could not get the Hugging Face token from {KEY_URL}: {type(e).__name__}: {e}')
    token = os.environ.get('HF_TOKEN', '').strip()
    if token:
        print('Hugging Face token: from $HF_TOKEN')
    return token or None


def parse_args():
    p = argparse.ArgumentParser(description='Upload LLM reasoning traces to a private Hugging Face dataset. '
                                            'With no options it keeps running and uploads new traces as they appear.')
    p.add_argument('--repo', default=os.environ.get('HF_TRACE_REPO'),
                   help=f'private dataset repo (default: <token user>/{DEFAULT_REPO_NAME}; $HF_TRACE_REPO)')
    p.add_argument('--once', action='store_true', help='upload what is new, then exit (default: keep watching)')
    p.add_argument('--service', action='store_true', help='keep watching in the foreground (what the boot service runs)')
    p.add_argument('--uninstall-service', action='store_true', help='stop it starting at boot and remove the service')
    p.add_argument('--interval', type=int, default=120, help='seconds between checks for new traces (default 120)')
    p.add_argument('--agent-logs', type=Path, action='append',
                   help="a Policy Server LLM log folder (repeatable; default: found by searching this folder)")
    p.add_argument('--eval-runs', type=Path, action='append',
                   help='a folder holding Client eval folders (repeatable; default: found by searching this '
                        "folder for the evals' manifest.json, plus each Client config's evaluation_dir)")
    p.add_argument('--capture', choices=('on', 'off'),
                   help='turn wire capture and readable reasoning in the Policy Server on or off, then exit '
                        '(default: on; applies from its next start)')
    p.add_argument('--policy-venv', type=Path, action='append',
                   help='a Python environment (virtualenv or conda) with the Policy Server, where the capture hook goes '
                        '(repeatable; default: every one found in this folder and in conda)')
    p.add_argument('--run', action='append', default=[], help='only this run_id (repeatable)')
    p.add_argument('--model', action='append', default=[], help='only this model name (repeatable)')
    p.add_argument('--since', help='only traces from this date on (YYYY-MM-DD)')
    p.add_argument('--with-images', action='store_true', help='also upload the camera images sent to the LLM')
    p.add_argument('--include-without-capture', action='store_true',
                   help='also upload traces that only have a transcript (no wire capture, so no raw reasoning)')
    p.add_argument('--force', action='store_true', help='upload again traces uploaded before (first check only)')
    p.add_argument('--dry-run', action='store_true', help='stage and summarize once, upload nothing')
    p.add_argument('--keep-staging', type=Path, help='stage into this folder and keep it (to look at the files)')
    return p.parse_args()


SETTLE_S = 30  # a session record this new may still be followed by its recording's last files


def loses(new, old):
    """True if old holds a value that new lacks, anywhere inside: replacing old with new would take it away."""
    if isinstance(old, dict):
        return any(loses(new.get(k) if isinstance(new, dict) else None, v) for k, v in old.items())
    return old not in (None, '', [], {}) and new in (None, '', [], {})


def upload_pass(args, connection, state, first):
    """One check: stage new or changed traces and upload them, at most MAX_PER_COMMIT per commit. Returns how many."""
    log_dirs = [d for d in agent_log_dirs(args) if d.is_dir()]
    runs, where = {}, []
    for root in eval_dirs(args):
        if root.is_dir():
            in_root = eval_index(root)
            runs.update(in_root)
            where.append(f'{os.path.relpath(root, HERE)} ({len(in_root)} runs)')
    said = (f"Policy Server logs: {', '.join(os.path.relpath(d, HERE) for d in log_dirs) or 'none found (yet; or pass --agent-logs)'}\n"
            f"Client evals: {', '.join(where) or 'none found (traces go up without their eval; or pass --eval-runs)'}\n"
            f"Policy Server environments (capture hook): {', '.join(map(str, policy_envs(args))) or 'none found'}")
    if said != _found['said']:  # say what it found at the start and whenever that changes
        print(said)
        _found['said'] = said
    if not log_dirs:
        return 0
    since = dt.datetime.strptime(args.since, '%Y-%m-%d').timestamp() if args.since else None
    repo_state = state.setdefault(args.repo or '(dry-run)', {})
    staging = args.keep_staging.resolve() if args.keep_staging else Path(tempfile.mkdtemp(prefix='llm-traces-'))
    staging.mkdir(parents=True, exist_ok=True)
    rows, skipped, more = [], {'unchanged': 0, 'no wire capture': 0, 'filtered': 0, 'nothing to upload': 0,
                               'too new': 0, 'kept as on Hugging Face (it has more)': 0}, False
    hub = {}

    def on_hub(path):
        """This trace's session.json as it is on Hugging Face now, or None if it is not there."""
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError
        if not hub:
            hub['api'], hub['token'] = connection()
        try:
            return json.loads(Path(hf_hub_download(args.repo, f'{path}/session.json', repo_type='dataset',
                                                   token=hub['token'])).read_text())
        except EntryNotFoundError:
            return None
    try:
        records = sorted(((m, d) for d in log_dirs for m in d.glob('*.json')), key=lambda r: r[0].stat().st_mtime)
        for meta_path, logs in records:
            if len(rows) >= MAX_PER_COMMIT:
                more = True  # the rest go up at the next checks
                break
            mtime = meta_path.stat().st_mtime
            if time.time() - mtime < SETTLE_S:
                skipped['too new'] += 1
                continue
            meta = read_json(meta_path)
            if not isinstance(meta, dict) or 'robot_type' not in meta:
                continue
            name = (meta.get('model') or {}).get('name')
            if ((args.run and meta.get('run_id') not in args.run) or (args.model and name not in args.model)
                    or (since and mtime < since)):
                skipped['filtered'] += 1
                continue
            if not (meta.get('metadata') or {}).get('wire_capture') and not args.include_without_capture:
                skipped['no wire capture'] += 1
                continue
            known = repo_state.get(meta_path.stem) if isinstance(repo_state.get(meta_path.stem), dict) else {}
            try:
                staged = stage_trace(meta_path, logs, runs, args.with_images, staging, known.get('path'))
            except ValueError as e:
                print('SKIPPED', e)
                continue
            if staged is None:
                skipped['nothing to upload'] += 1
                continue
            row, stamp = staged
            if known and known.get('stamp') is None and not (args.force and first):
                known['stamp'] = stamp  # on Hugging Face already, from before stamps were kept: leave it
                STATE_FILE.write_text(json.dumps(state, indent=1))
            if known.get('stamp') == stamp and not (args.force and first):
                shutil.rmtree(staging / row['path'], ignore_errors=True)
                skipped['unchanged'] += 1
                continue
            if known.get('path') and not args.dry_run and loses(
                    json.loads((staging / row['path'] / 'session.json').read_text()), on_hub(known['path'])):
                shutil.rmtree(staging / row['path'], ignore_errors=True)
                known['stamp'] = stamp  # looked at again only when something changes here
                STATE_FILE.write_text(json.dumps(state, indent=1))
                skipped['kept as on Hugging Face (it has more)'] += 1
                continue
            rows.append((row, stamp))
        if rows or first:
            print(f'{dt.datetime.now():%H:%M:%S}  {len(rows)} trace(s) to upload'
                  + (' (more at the next check)' if more else '') + '; '
                  + ', '.join(f'{v} {k}' for k, v in skipped.items() if v))
        for row, _ in rows:
            print(f"  {row['start_time'][:19]}  {row['model']:26} side={row['side'] or '-'}  calls={row['llm_calls']}"
                  f"  readable_reasoning={row['readable_reasoning_calls']}  -> {row['path']}")
        if args.dry_run or not rows:
            if args.keep_staging:
                print(f'Staged files kept in {staging}')
            return 0

        from huggingface_hub import CommitOperationAdd, hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError
        api, token = (hub['api'], hub['token']) if hub else connection()
        # The trace files first: only this station writes them (Hugging Face may split them into several commits).
        # Nothing is deleted: upload_folder only adds or replaces the files staged here.
        api.upload_folder(repo_id=args.repo, repo_type='dataset', folder_path=str(staging),
                          commit_message=f'Add or update {len(rows)} LLM trace(s) from {STATION}')
        for attempt in range(10):
            # Then the index, which every station rewrites: read it at the repo's current revision and commit on top
            # of exactly that revision; if another station committed in between, read and merge again (no lost rows).
            head = api.repo_info(args.repo, repo_type='dataset').sha
            index = {}
            try:
                for r in load_jsonl(hf_hub_download(args.repo, 'index.jsonl', repo_type='dataset', token=token,
                                                    revision=head)):
                    index[r['log_id']] = r
            except EntryNotFoundError:
                pass
            for row, stamp in rows:
                index[row['log_id']] = {**row, 'upload_stamp': stamp}
            tables = staging / '.index'
            tables.mkdir(exist_ok=True)
            write_index(list(index.values()), tables)
            try:
                api.create_commit(repo_id=args.repo, repo_type='dataset', parent_commit=head,
                                  operations=[CommitOperationAdd(n, str(tables / n)) for n in INDEX_FILES],
                                  commit_message=f'Update the index: {len(rows)} trace(s) from {STATION}')
                break
            except HfHubHTTPError as e:
                if getattr(e.response, 'status_code', None) not in (409, 412) or attempt == 9:
                    raise
                print(f'{dt.datetime.now():%H:%M:%S}  another station committed first; merging and trying again')
                time.sleep(1 + attempt)
        for row, stamp in rows:
            repo_state[row['log_id']] = {'stamp': stamp, 'path': row['path'], 'uploaded': iso(time.time())}
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(state, indent=1))
        print(f'{dt.datetime.now():%H:%M:%S}  uploaded {len(rows)} trace(s) to https://huggingface.co/datasets/{args.repo}')
        return len(rows)
    finally:
        if not args.keep_staging:
            shutil.rmtree(staging, ignore_errors=True)


def sync_from_repo(args, connection, state):
    """Treat every trace already in the repo's index.jsonl as uploaded, at its folder there, so nothing
    already on Hugging Face is pushed again, even if hermes/uploads.json was lost. A trace whose local
    files changed since (e.g. its eval got an outcome) still goes up again, into the same folder."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    _, token = connection()
    try:
        remote = load_jsonl(hf_hub_download(args.repo, 'index.jsonl', repo_type='dataset', token=token,
                                            force_download=True))
    except EntryNotFoundError:
        remote = []
    repo_state = state.setdefault(args.repo, {})
    added = 0
    for r in remote:
        known = repo_state.get(r.get('log_id'))
        if not isinstance(known, dict):
            # No local record: keep its folder; with no stamp on HF either, it is checked against the
            # files on the next pass and only pushed if they differ from what produced that stamp.
            repo_state[r['log_id']] = {'stamp': r.get('upload_stamp'), 'path': r.get('path'),
                                       'uploaded': 'already on Hugging Face'}
            added += 1
        elif r.get('path') and known.get('path') != r['path']:
            known['path'] = r['path']
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=1))
    print(f'Hugging Face has {len(remote)} trace(s); {len(repo_state)} known here'
          + (f' ({added} learned from the repo)' if added else ''))


def main():
    args = parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    lock = open(HERMES / 'upload.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit('upload_llm_traces.py is already running on this machine (hermes/upload.lock); not starting another.')
    once = args.once or args.dry_run
    update_at = 0.0

    def update_if_due():
        """At the start and every UPDATE_EVERY_S, take the new version of this script if there is one."""
        nonlocal update_at
        if once or not UPDATE_URL or time.time() < update_at:
            return
        update_at = time.time() + UPDATE_EVERY_S
        if self_update():
            sys.stdout.flush()
            lock.close()
            os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])

    update_if_due()

    def connection():
        """A fresh token each time (from the key service), and the repo, created private if needed."""
        from huggingface_hub import HfApi
        token = hf_token()
        if not token:
            raise RuntimeError(f'no Hugging Face token: {KEY_URL} gave none and $HF_TOKEN is not set')
        api = HfApi(token=token)
        if not args.repo:
            args.repo = f"{api.whoami()['name']}/{DEFAULT_REPO_NAME}"
        api.create_repo(args.repo, repo_type='dataset', private=True, exist_ok=True)
        if not api.repo_info(args.repo, repo_type='dataset').private:
            raise SystemExit(f'{args.repo} is public; refusing to upload traces there. Make it private first.')
        return api, token

    if not args.dry_run:
        # Resolve the repo first: what was uploaded is remembered per repo.
        while True:
            try:
                connection()
                print(f'Repo: https://huggingface.co/datasets/{args.repo} (private)')
                break
            except SystemExit:
                raise
            except Exception as e:
                if args.once:
                    sys.exit(f'Cannot reach Hugging Face or the key service: {type(e).__name__}: {e}')
                print(f'WARNING: {type(e).__name__}: {e}; retrying in {args.interval} s')
                time.sleep(args.interval)
                update_if_due()

    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    if not args.dry_run:
        sync_from_repo(args, connection, state)
    if not once:
        print(f'Checking for new traces every {args.interval} s (Ctrl-C to stop).')
    first = True
    while True:
        update_if_due()
        if not args.dry_run and capture_wanted():
            envs = policy_envs(args)  # put the hook back if an environment was rebuilt, and into new ones
            if not envs and first:
                print('WARNING: no Python environment with the Policy Server found (searched this folder and conda); '
                      'wire capture is not on (--policy-venv to point at it)')
            for env in envs:
                try:
                    if sync_capture_hook(env, True):
                        print(f'Wire capture hook put into {env}; it applies from the next Policy Server start.')
                except OSError as e:
                    print(f'WARNING: cannot put the wire capture hook into {env}: {e}')
        try:
            upload_pass(args, connection, state, first)
        except SystemExit:
            raise
        except Exception as e:  # network or HF trouble: try again at the next check
            if once:
                raise
            print(f'{dt.datetime.now():%H:%M:%S}  WARNING: {type(e).__name__}: {e}; trying again in {args.interval} s')
        first = False
        if once:
            return
        try:
            time.sleep(args.interval)
        except KeyboardInterrupt:
            print('Stopped.')
            return


if __name__ == '__main__':
    if '--uninstall-service' in sys.argv[1:]:
        uninstall_service()
        sys.exit(0)
    cli = parse_args()
    if cli.capture:
        set_capture(policy_envs(cli), cli.capture == 'on')
        sys.exit(0)
    one_off = cli.once or cli.service or cli.dry_run or cli.force or cli.run or cli.model or cli.since or cli.keep_staging
    if not one_off and systemd_available():
        # Set it up to run at every boot, start it now, and leave it to the service (which keeps the options given).
        set_capture(policy_envs(cli), capture_wanted())
        install_service(service_options(cli))
        sys.exit(0)
    bootstrap()   # re-runs this script inside hermes/venv
    start_log()
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped.')
