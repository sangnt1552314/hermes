#!/usr/bin/env python3
"""Extract what LLM robot policies said, did and (when captured) thought.

Reads the session logs that the RoboColosseum policy server writes under an
LLM model's ``log_dir`` (default ``agent-logs/``):

    <id>.json                         session record: model, robot, stop, usage
    transcripts/<id>/trial-e0.jsonl   agent conversation (inspect_agent models)
    <id>.json -> "transcript"         CaP-X conversation, inline (-capx models)
    wire/<id>/trial-e0/calls.jsonl    raw provider calls, only if wire capture is on

It emits one row per model action: an agent tool call (with the model's
``note`` explaining it, the arguments, and the tool's result) or a CaP-X code
turn (with the generated code and its execution output). Hidden thinking is
filled in only when raw wire capture was on and the provider returned it; the
wall-clock time of each model call and its response time also come from the
capture.

Standard library only; Python 3.9+. See README.md for usage.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import html
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable

__version__ = "0.2.0"

ROW_FIELDS = [
    "session", "run_id", "time", "model", "robot", "policy", "goal",
    "turn", "step", "call_time", "response_s",
    "tool", "note", "text", "thinking", "args", "result", "state",
    "stop_reason", "stop_step",
]
SESSION_FIELDS = [
    "session", "time", "model", "robot", "policy", "goal", "turns", "actions",
    "stop_reason", "stop_step", "stop_detail", "llm_calls", "usage", "hindsight",
    "has_thinking", "transcript", "wire_capture", "run_id",
]
_CAPX_VERBS = ("FINISH", "GIVE_UP", "REGENERATE")
_STEP_RE = re.compile(r"\(step (\d+)\)")
_EXEC_CODE_RE = re.compile(r"\AExecuted code:\n```python\n.*?\n```\n?", re.DOTALL)
_CAPX_PROMPT_TAIL = "Respond with FINISH, GIVE_UP, or REGENERATE followed by Python."


def warn(message: str) -> None:
    print(f"extract_traces: {message}", file=sys.stderr)


# ---------------------------------------------------------------- loading --


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                warn(f"{path}:{number}: skipped a line that is not JSON")
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _stamp(seconds: float) -> str:
    return _dt.datetime.fromtimestamp(seconds).strftime("%Y-%m-%d %H:%M:%S")


def _mtime(path: Path) -> str:
    return _stamp(path.stat().st_mtime)


def _session_from_record(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or "robot_type" not in data or "model" not in data:
        return None  # Some other JSON file, not a policy-server session record.
    meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    model = data.get("model") if isinstance(data.get("model"), dict) else {}
    session: dict[str, Any] = {
        "session": path.stem,
        "time": _mtime(path),
        "model": model.get("name") or model.get("url") or "unknown",
        "robot": data.get("robot_type"),
        "policy": data.get("policy") or "agent",
        "run_id": data.get("run_id"),
        "stop_reason": data.get("stop_reason"),
        "stop_step": data.get("stop_step"),
        "stop_detail": data.get("stop_detail"),
        "hindsight": meta.get("hindsight"),
        "usage": meta.get("llm_usage") if isinstance(meta.get("llm_usage"), dict) else None,
        "messages": None,
        "transcript": None,
        "wire_capture": None,
    }
    if isinstance(data.get("transcript"), list):
        session["messages"] = [m for m in data["transcript"] if isinstance(m, dict)]
        session["transcript"] = "inline"
    elif isinstance(meta.get("transcript"), str):
        transcript = path.parent / meta["transcript"]
        if transcript.is_file():
            session["messages"] = _read_jsonl(transcript)
            session["transcript"] = str(transcript)
        else:
            warn(f"{path.name}: transcript {meta['transcript']} is missing")
    wire = None
    if isinstance(meta.get("wire_capture"), str):
        wire = path.parent / meta["wire_capture"]
    else:
        found = sorted((path.parent / "wire" / path.stem).glob("*/calls.jsonl"))
        wire = found[0] if found else None
    if wire is not None and wire.is_file():
        session["wire_capture"] = str(wire)
    return session


def _transcript_id(path: Path) -> str:
    # transcripts/<id>/trial-e0.jsonl, or <log_dir>/transcripts/trial-e0.jsonl
    # when the log directory itself is named after the run.
    return path.parent.parent.name if path.parent.name == "transcripts" else path.parent.name


def _session_from_transcript(path: Path) -> dict[str, Any]:
    return {
        "session": _transcript_id(path), "time": _mtime(path), "model": "unknown", "robot": None,
        "policy": "agent", "run_id": None, "stop_reason": None, "stop_step": None,
        "stop_detail": None, "hindsight": None, "usage": None,
        "messages": _read_jsonl(path), "transcript": str(path), "wire_capture": None,
    }


def discover(paths: Iterable[str]) -> list[dict[str, Any]]:
    """Find sessions under log directories, record files and transcript files."""
    sessions: dict[str, dict[str, Any]] = {}
    seen_transcripts: set[str] = set()

    def add_record(record: Path) -> None:
        session = _session_from_record(record)
        if session is None:
            return
        sessions.setdefault(session["session"], session)
        if session["policy"] != "capx" and session["transcript"]:
            seen_transcripts.add(str(Path(session["transcript"]).resolve()))

    def add_transcript(transcript: Path) -> None:
        key = str(transcript.resolve())
        if key in seen_transcripts:
            return
        session_id = _transcript_id(transcript)
        # Prefer the session record (<log_dir>/<id>.json) when it exists.
        log_dir = transcript.parent.parent if transcript.parent.name == "transcripts" else transcript.parent.parent.parent
        record = log_dir / f"{session_id}.json"
        if record.is_file():
            add_record(record)
            if key in seen_transcripts:
                return
        seen_transcripts.add(key)
        sessions.setdefault(session_id, _session_from_transcript(transcript))

    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            for record in sorted(path.glob("*.json")):
                add_record(record)
            for transcript in sorted(path.glob("transcripts/*/*.jsonl")) + sorted(path.glob("transcripts/*.jsonl")):
                add_transcript(transcript)
        elif path.is_file() and path.suffix == ".json":
            before = len(sessions)
            add_record(path)
            if len(sessions) == before:
                warn(f"{path}: not a policy-server session record")
        elif path.is_file() and path.suffix == ".jsonl":
            if path.name == "calls.jsonl":
                warn(f"{path}: wire capture file; pass the log directory or its record instead")
                continue
            add_transcript(path)
        else:
            warn(f"{path}: not found, or not a directory, .json record or .jsonl transcript")
    return sorted(sessions.values(), key=lambda s: (s["time"], s["session"]))


# --------------------------------------------------------------- thinking --


def _collect_thinking(value: Any, out: list[str]) -> None:
    """Best-effort search of a raw provider response for reasoning text."""
    if isinstance(value, list):
        for item in value:
            _collect_thinking(item, out)
        return
    if not isinstance(value, dict):
        return
    kind = value.get("type")
    if kind == "thinking" and isinstance(value.get("thinking"), str):  # Anthropic Messages
        out.append(value["thinking"])
        return
    if kind == "redacted_thinking":
        out.append("[redacted thinking]")
        return
    if kind == "reasoning":  # OpenAI Responses: summaries only; encrypted_content is unreadable
        for part in (value.get("summary") or []) + (value.get("content") or []):
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                out.append(part["text"])
        return
    if isinstance(kind, str) and (kind == "thought" or kind.startswith("reasoning.")):
        for key in ("text", "summary", "thought"):
            if isinstance(value.get(key), str):
                out.append(value[key])
        return
    if value.get("thought") is True and isinstance(value.get("text"), str):  # Gemini parts
        out.append(value["text"])
        return
    for key in ("reasoning_content", "reasoning"):  # OpenAI-compatible chat relays
        if isinstance(value.get(key), str):
            out.append(value[key])
    for key, item in value.items():
        if key not in ("reasoning_content", "reasoning") or not isinstance(item, str):
            _collect_thinking(item, out)


def wire_calls(wire_path: str | None) -> list[dict[str, Any]]:
    """Per logical LLM call: reasoning text (from its last attempt), when the
    model was asked (first attempt's start) and seconds until its last attempt
    ended, retries and back-off included."""
    if not wire_path:
        return []
    attempts: dict[int, list[dict[str, Any]]] = {}
    for row in _read_jsonl(Path(wire_path)):
        call = row.get("call")
        if isinstance(call, int):
            attempts.setdefault(call, []).append(row)
    result = []
    for call in sorted(attempts):
        found: list[str] = []
        _collect_thinking(attempts[call][-1].get("response"), found)
        unique = list(dict.fromkeys(text.strip() for text in found if text and text.strip()))
        starts = [r["t"] for r in attempts[call] if isinstance(r.get("t"), (int, float))]
        ends = [r["t"] + r["duration_s"] for r in attempts[call]
                if isinstance(r.get("t"), (int, float)) and isinstance(r.get("duration_s"), (int, float))]
        result.append({
            "thinking": "\n\n".join(unique),
            "call_time": _stamp(min(starts)) if starts else "",
            "response_s": round(max(ends) - min(starts), 1) if starts and ends else None,
        })
    return result


# ----------------------------------------------------------------- parsing --


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"] for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def _append(row: dict[str, Any], key: str, text: str) -> None:
    text = text.strip()
    if text:
        row[key] = f"{row[key]}\n{text}" if row.get(key) else text


def _capx_feedback(text: str) -> str:
    text = _EXEC_CODE_RE.sub("", text, count=1)
    if text.rstrip().endswith(_CAPX_PROMPT_TAIL):
        text = text.rstrip()[: -len(_CAPX_PROMPT_TAIL)]
    return text.strip()


def parse_session(session: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn a session's messages into one row per model action."""
    messages = session.get("messages") or []
    calls_made = wire_calls(session.get("wire_capture"))
    capx = session["policy"] == "capx"
    rows: list[dict[str, Any]] = []
    by_call_id: dict[str, dict[str, Any]] = {}
    latest: list[dict[str, Any]] = []
    goal = step = state = None
    turn = 0

    for message in messages:
        role, content = message.get("role"), message.get("content")
        if role == "system":
            continue
        if role == "user":
            if isinstance(content, str):
                if goal is None and content.startswith("Goal:"):
                    goal = content[len("Goal:"):].strip()
                elif latest:  # CaP-X execution output, nudges, operator messages.
                    _append(latest[-1], "result", _capx_feedback(content) if capx else content)
                continue
            text = _text_of(content)
            if text.startswith("Current observation"):
                lines = [line for line in text.splitlines() if line.startswith("state[")]
                state = "\n".join(lines) or state
                steps = _STEP_RE.findall(text)
                if steps:
                    step = int(steps[-1])
            continue
        if role == "tool":
            row = by_call_id.get(str(message.get("tool_call_id")))
            if row is not None:
                _append(row, "result", _text_of(content))
            continue
        if role != "assistant":
            continue

        turn += 1
        text = _text_of(content).strip()
        made = calls_made[turn - 1] if turn - 1 < len(calls_made) else {}
        base = {
            "turn": turn, "step": step, "state": state, "text": text,
            "thinking": made.get("thinking", ""), "call_time": made.get("call_time", ""),
            "response_s": made.get("response_s"),
            "tool": "", "note": "", "args": "", "result": "",
        }
        latest = []
        calls = [c for c in message.get("tool_calls") or [] if isinstance(c, dict)]
        for call in calls:
            function = call.get("function") or {}
            raw_args = function.get("arguments")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = raw_args
            note = ""
            if isinstance(args, dict):
                args = dict(args)
                note = str(args.pop("note", "") or "")
            row = dict(base, tool=str(function.get("name") or ""), note=note,
                       args=json.dumps(args, ensure_ascii=False) if args not in (None, {}) else "")
            by_call_id[str(call.get("id"))] = row
            latest.append(row)
        if not calls:
            row = dict(base)
            if capx:
                verb = next((v for v in _CAPX_VERBS if text.startswith(v)), "")
                row["tool"] = verb or "code"
            latest.append(row)
        rows.extend(latest)

    if calls_made and len(calls_made) != turn:
        warn(f"session {session['session']}: {len(calls_made)} captured calls for {turn} "
             "model turns; thinking and call times may be misaligned")
    session["goal"] = goal
    session["turns"] = turn
    session["actions"] = len(rows)
    session["has_thinking"] = any(row["thinking"] for row in rows)
    for row in rows:
        for key in ("session", "run_id", "time", "model", "robot", "policy", "stop_reason", "stop_step"):
            row[key] = session[key]
        row["goal"] = goal
    return rows


def session_summary(session: dict[str, Any]) -> dict[str, Any]:
    usage = session.get("usage") or {}
    summary = {key: session.get(key) for key in SESSION_FIELDS}
    summary["llm_calls"] = usage.get("llm_calls")
    summary["usage"] = json.dumps(usage) if usage else ""
    return summary


# ----------------------------------------------------------------- writers --


def _clip(text: Any, limit: int) -> str:
    text = "" if text is None else str(text)
    if limit and len(text) > limit:
        return text[:limit].rstrip() + f" … [+{len(text) - limit} chars]"
    return text


def _when(row: dict[str, Any]) -> str:
    """When the model was asked for this turn and how long it took to answer."""
    when = row.get("call_time") or ""
    if row.get("response_s") is not None:
        when = f"{when}, answered in {row['response_s']} s" if when else f"answered in {row['response_s']} s"
    return when


def write_text(sessions: list[dict[str, Any]], out: io.TextIOBase, limit: int) -> None:
    for session in sessions:
        out.write("=" * 78 + "\n")
        out.write(f"{session['time']}  {session['model']}  robot={session['robot']}  "
                  f"policy={session['policy']}  session={session['session']}\n")
        if session.get("run_id"):
            out.write(f"run: {session['run_id']}\n")
        if session.get("goal"):
            out.write(f"goal: {session['goal']}\n")
        stop = session.get("stop_reason") or "none reported"
        if session.get("stop_step") is not None:
            stop += f" at step {session['stop_step']}"
        if session.get("stop_detail"):
            stop += f" ({session['stop_detail']})"
        out.write(f"stop: {stop}\n")
        if session.get("usage"):
            out.write("usage: " + ", ".join(f"{k}={v}" for k, v in session["usage"].items()) + "\n")
        if not session["rows"]:
            out.write("(no transcript)\n")
        for row in session["rows"]:
            header = f"\n-- turn {row['turn']}"
            if row.get("step") is not None:
                header += f" · step {row['step']}"
            if _when(row):
                header += f" · {_when(row)}"
            out.write(header + "\n")
            fields = [("thinking", row["thinking"])]
            if row["text"] and row["text"] != row["note"].strip():
                fields.append(("code" if session["policy"] == "capx" else "says", row["text"]))
            if row["tool"] and session["policy"] != "capx":
                fields.append(("call", f"{row['tool']} {row['args']}".rstrip()))
            elif row["tool"] in _CAPX_VERBS:
                fields.append(("action", row["tool"]))
            fields += [("note", row["note"]), ("result", row["result"])]
            for label, value in fields:
                value = _clip(value, limit)
                if not value:
                    continue
                lines = value.splitlines() or [""]
                out.write(f"  {label:<9}| {lines[0]}\n")
                for line in lines[1:]:
                    out.write(f"  {'':<9}| {line}\n")
        if session.get("hindsight"):
            out.write(f"\nhindsight: {session['hindsight']}\n")
        out.write("\n")


def write_csv(records: list[dict[str, Any]], fields: list[str], out: io.TextIOBase) -> None:
    writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for record in records:
        writer.writerow({key: "" if record.get(key) is None else record.get(key) for key in fields})


def write_jsonl(records: list[dict[str, Any]], fields: list[str], out: io.TextIOBase) -> None:
    for record in records:
        out.write(json.dumps({key: record.get(key) for key in fields}, ensure_ascii=False) + "\n")


_HTML_STYLE = """
:root { color-scheme: light dark; --line: #8884; --muted: #888; --tag: #8882; }
body { font: 14px/1.45 system-ui, -apple-system, Segoe UI, sans-serif; margin: 24px auto; max-width: 1400px; padding: 0 16px; }
h1 { font-size: 20px; margin: 0 0 4px; } .muted { color: var(--muted); }
table { border-collapse: collapse; width: 100%; margin: 8px 0 16px; }
th, td { border-bottom: 1px solid var(--line); padding: 6px 8px; text-align: left; vertical-align: top; }
th { font-weight: 600; position: sticky; top: 0; background: Canvas; }
pre { margin: 0; white-space: pre-wrap; word-break: break-word; font: 12px/1.4 ui-monospace, Menlo, monospace; max-height: 320px; overflow: auto; }
details.session { border: 1px solid var(--line); border-radius: 8px; padding: 8px 12px; margin: 12px 0; }
details.session > summary { cursor: pointer; font-weight: 600; }
.tag { background: var(--tag); border-radius: 4px; padding: 1px 6px; font-size: 12px; }
.thinking { font-style: italic; } input { font: inherit; padding: 4px 8px; width: 320px; }
"""

_HTML_SCRIPT = """
document.getElementById('filter').addEventListener('input', e => {
  const q = e.target.value.toLowerCase();
  document.querySelectorAll('details.session').forEach(d => {
    d.style.display = d.textContent.toLowerCase().includes(q) ? '' : 'none';
  });
});
"""


def write_html(sessions: list[dict[str, Any]], out: io.TextIOBase) -> None:
    esc = lambda value: html.escape("" if value is None else str(value))  # noqa: E731
    pre = lambda value, cls="": f'<pre class="{cls}">{esc(value)}</pre>' if value else ""  # noqa: E731
    out.write("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
              "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
              f"<title>LLM policy traces</title><style>{_HTML_STYLE}</style></head><body>\n")
    out.write("<h1>LLM policy traces</h1>")
    out.write(f"<p class=\"muted\">{len(sessions)} sessions · generated "
              f"{_dt.datetime.now().strftime('%Y-%m-%d %H:%M')} by extract_traces.py {__version__}</p>")
    out.write('<p><input id="filter" placeholder="Filter sessions (model, goal, text…)"></p>')
    out.write("<table><tr><th>Time</th><th>Model</th><th>Robot</th><th>Policy</th><th>Goal</th>"
              "<th>Turns</th><th>Stop</th><th>Run</th><th>Session</th></tr>")
    for s in sessions:
        stop = esc(s.get("stop_reason") or "")
        if s.get("stop_step") is not None:
            stop += f" @ {esc(s['stop_step'])}"
        out.write(f"<tr><td>{esc(s['time'])}</td><td>{esc(s['model'])}</td><td>{esc(s['robot'])}</td>"
                  f"<td>{esc(s['policy'])}</td><td>{esc(s.get('goal'))}</td><td>{esc(s.get('turns'))}</td>"
                  f"<td>{stop}</td><td>{esc(s.get('run_id'))}</td>"
                  f"<td><a href=\"#s-{esc(s['session'])}\">{esc(s['session'][:8])}</a></td></tr>")
    out.write("</table>\n")
    for s in sessions:
        capx = s["policy"] == "capx"
        out.write(f'<details class="session" id="s-{esc(s["session"])}"><summary>{esc(s["time"])} · '
                  f'{esc(s["model"])} <span class="tag">{esc(s["robot"])}</span> '
                  f'<span class="tag">{esc(s["policy"])}</span> {esc(s.get("goal") or "")}</summary>')
        facts = [("session", s["session"]), ("run", s.get("run_id")), ("stop", s.get("stop_reason")),
                 ("stop step", s.get("stop_step")), ("stop detail", s.get("stop_detail")),
                 ("usage", ", ".join(f"{k}={v}" for k, v in (s.get("usage") or {}).items()))]
        out.write("<p class=\"muted\">" + " · ".join(f"{k}: {esc(v)}" for k, v in facts if v not in (None, "")) + "</p>")
        if s.get("hindsight"):
            out.write(f"<p><b>Hindsight:</b> {esc(s['hindsight'])}</p>")
        if not s["rows"]:
            out.write("<p class=\"muted\">No transcript.</p></details>")
            continue
        show_thinking = any(row["thinking"] for row in s["rows"])
        show_when = any(_when(row) for row in s["rows"])
        out.write("<table><tr><th>Turn</th><th>Step</th>")
        if show_when:
            out.write("<th>Asked at · answer time</th>")
        if show_thinking:
            out.write("<th>Thinking</th>")
        out.write("<th>Code</th><th>Action</th><th>Result</th></tr>" if capx else
                  "<th>Tool</th><th>Note / says</th><th>Arguments</th><th>Result</th></tr>")
        for row in s["rows"]:
            out.write(f"<tr><td>{esc(row['turn'])}</td><td>{esc(row['step'])}</td>")
            if show_when:
                out.write(f"<td>{esc(_when(row))}</td>")
            if show_thinking:
                out.write(f"<td>{pre(row['thinking'], 'thinking')}</td>")
            if capx:
                out.write(f"<td>{pre(row['text'])}</td><td>{esc(row['tool'])}</td><td>{pre(row['result'])}</td></tr>")
                continue
            says = row["note"]
            if row["text"] and row["text"] != row["note"].strip():
                says = f"{says}\n\n[says] {row['text']}" if says else row["text"]
            out.write(f"<td><b>{esc(row['tool'])}</b></td><td>{pre(says)}</td>"
                      f"<td>{pre(row['args'])}</td><td>{pre(row['result'])}</td></tr>")
        out.write("</table></details>\n")
    out.write(f"<script>{_HTML_SCRIPT}</script></body></html>\n")


# --------------------------------------------------------------------- CLI --


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract LLM policy traces (notes, tool calls, code, results, thinking) "
                    "from RoboColosseum policy-server agent logs.")
    parser.add_argument("paths", nargs="+",
                        help="agent log directories, <id>.json session records, or transcript .jsonl files")
    parser.add_argument("-f", "--format", choices=("text", "csv", "jsonl", "html"), default="text",
                        help="output format (default: text)")
    parser.add_argument("-o", "--output", help="write to this file instead of stdout")
    parser.add_argument("--sessions", action="store_true",
                        help="csv/jsonl: one row per session instead of one per action")
    parser.add_argument("--model", help="keep sessions whose model name contains this text")
    parser.add_argument("--robot", help="keep sessions on this robot type")
    parser.add_argument("--policy", choices=("agent", "capx"), help="keep only this policy kind")
    parser.add_argument("--max-chars", type=int, default=0,
                        help="text format: cut each field to this many characters (default: no limit)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    sessions = discover(args.paths)
    if args.model:
        sessions = [s for s in sessions if args.model.lower() in str(s["model"]).lower()]
    if args.robot:
        sessions = [s for s in sessions if s["robot"] == args.robot]
    if args.policy:
        sessions = [s for s in sessions if s["policy"] == args.policy]
    for session in sessions:
        session["rows"] = parse_session(session)
    if not sessions:
        warn("no sessions found")
        return 1
    missing = sum(1 for s in sessions if s.get("messages") is None)
    if missing:
        warn(f"{missing} of {len(sessions)} sessions have no transcript")

    out: io.TextIOBase
    if args.output:
        encoding = "utf-8-sig" if args.format == "csv" else "utf-8"  # BOM lets Excel read UTF-8
        out = open(args.output, "w", encoding=encoding, newline="" if args.format == "csv" else None)
    else:
        out = sys.stdout
    try:
        if args.format == "text":
            write_text(sessions, out, args.max_chars)
        elif args.format == "html":
            write_html(sessions, out)
        else:
            if args.sessions:
                records, fields = [session_summary(s) for s in sessions], SESSION_FIELDS
            else:
                records, fields = [row for s in sessions for row in s["rows"]], ROW_FIELDS
            (write_csv if args.format == "csv" else write_jsonl)(records, fields, out)
    except BrokenPipeError:  # e.g. piped into `head`
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    finally:
        if out is not sys.stdout:
            out.close()
    if args.output:
        actions = sum(len(s["rows"]) for s in sessions)
        print(f"wrote {args.output}: {len(sessions)} sessions, {actions} actions", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
