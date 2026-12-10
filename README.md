# hermes

Tools for reading what LLM robot policies did during RoboColosseum evaluations.

## extract_traces.py

`extract_traces.py` reads the logs that the RoboColosseum policy server writes
for LLM models. It shows, turn by turn, what each model observed, said, decided
and did. It is a single Python file with no dependencies (Python 3.9+).

For each session it prints:

| What | Where it comes from | Agent models | CaP-X (`-capx`) models |
|---|---|---|---|
| Goal, model, robot, stop reason and step | session record | yes | yes |
| **Run**: the Router run ID, on every action row | session record | yes | yes |
| **Note**: the model's own explanation of each action ("what I see, why I chose this") | required `note` argument on every tool call | yes | n/a |
| **Says**: any free text the model wrote alongside the call | assistant message | yes | n/a |
| **Tool call**: tool name and arguments (`move_joints`, `take_pic`, `done`, …) | assistant tool calls | yes | n/a |
| **Code**: the Python the model generated, and FINISH / GIVE_UP / REGENERATE | assistant message | n/a | yes |
| **Result**: what the tool or code execution returned | tool result / execution report | yes | yes |
| Control step and robot state at each turn | observation messages | yes | state only |
| Hindsight: the model's lessons when it stops | session record | when reported | no |
| Token usage | session record | yes | no |
| **Thinking**: the model's hidden reasoning | raw provider capture | only with [raw capture on](#turning-on-raw-capture-thinking) | not available |
| **Asked at / answer time**: when the model was asked for each turn, and how many seconds it took to answer | raw provider capture | only with [raw capture on](#turning-on-raw-capture-thinking) | not available |

## Download

The repository is private. Use any of these with an account that has access:

```bash
# Whole repository
gh repo clone sangnt1552314/hermes
# or: git clone https://github.com/sangnt1552314/hermes.git

# Only the script
gh api repos/sangnt1552314/hermes/contents/extract_traces.py \
  -H "Accept: application/vnd.github.raw" > extract_traces.py
```

If the repository is made public, this also works without logging in:

```bash
curl -fsSLO https://raw.githubusercontent.com/sangnt1552314/hermes/master/extract_traces.py
```

## Where the logs are

The logs are written on the machine that runs the policy server, not on the
robot client, and they are not uploaded to the Router. They go in the `log_dir`
of the LLM model's settings, which defaults to `agent-logs/`. This path is
relative to the directory the policy server was started from.

```
agent-logs/
  <id>.json                          one record per session (model, robot, stop, usage, hindsight)
  transcripts/<id>/trial-e0.jsonl    agent conversation, one message per line
  wire/<id>/trial-e0/calls.jsonl     raw provider calls (only with raw capture on)
  wire/<id>/blobs/<sha256>.png       camera frames sent to the model (only with raw capture on)
```

CaP-X sessions keep their conversation inside `<id>.json` under `"transcript"`.

If the server runs on another machine, copy the folder first:

```bash
rsync -av <server>:<policy-server-dir>/agent-logs/ ./agent-logs/
```

## Usage

```bash
# Readable trace of every session, oldest first
python3 extract_traces.py agent-logs | less

# One model, long fields cut to 400 characters
python3 extract_traces.py agent-logs --model ergo --max-chars 400

# Self-contained web page with a filter box, one collapsible section per session
python3 extract_traces.py agent-logs -f html -o traces.html

# Spreadsheet with one row per action (opens in Excel / Google Sheets / pandas)
python3 extract_traces.py agent-logs -f csv -o actions.csv

# One row per session: goal, number of actions, stop reason, usage, hindsight
python3 extract_traces.py agent-logs -f csv --sessions -o sessions.csv

# JSON Lines for scripts
python3 extract_traces.py agent-logs -f jsonl -o actions.jsonl

# A single session, by record or by transcript
python3 extract_traces.py agent-logs/<id>.json
python3 extract_traces.py agent-logs/transcripts/<id>/trial-e0.jsonl
```

You can pass several log folders at once. Sessions are sorted by the time their
record was written.

| Option | Meaning |
|---|---|
| `-f, --format` | `text` (default), `html`, `csv` or `jsonl` |
| `-o, --output` | Write to a file instead of the terminal |
| `--sessions` | `csv`/`jsonl`: one row per session instead of one per action |
| `--model TEXT` | Keep sessions whose model name contains `TEXT` (case-insensitive) |
| `--robot NAME` | Keep sessions on this robot type (`so101`, `yam`, …) |
| `--policy agent\|capx` | Keep only agent or only CaP-X sessions |
| `--max-chars N` | `text`: cut each field to `N` characters |

### Columns (`csv` / `jsonl`, one row per action)

| Column | Meaning |
|---|---|
| `session`, `run_id`, `model`, `robot`, `policy`, `goal` | Which session and Router run the action belongs to |
| `time` | When the session record was last written (about when the session ended); the same for every row of a session |
| `turn` | The model's reply number in the session (1, 2, …) |
| `step` | Robot control step of the observation the model was answering (agent models) |
| `call_time` | Wall-clock time the model was asked for this turn (first attempt), when raw capture was on |
| `response_s` | Seconds until the model's answer arrived, retries and back-off included, when raw capture was on |
| `tool` | Tool called (agent), or `code` / `FINISH` / `GIVE_UP` / `REGENERATE` (CaP-X) |
| `note` | The model's explanation passed with the tool call |
| `text` | Free text the model wrote (agent), or the generated code (CaP-X) |
| `thinking` | Hidden reasoning, when raw capture was on and the provider returned it |
| `args` | Tool arguments as JSON, without `note` |
| `result` | Tool result or code execution output, plus any nudge the model received |
| `state` | Robot state lines from the observation |
| `stop_reason`, `stop_step` | How and when the session stopped |

Some agent models repeat their note as free text. The text and HTML views show
it once; `csv` and `jsonl` keep both columns.

## Turning on raw capture (thinking)

By default the policy server does not save raw provider calls, so the models'
hidden thinking is lost. The agent plugin it uses (`inspect-robots-agent`) can
record every request and response. The policy server turns this off at
`src/colosseum_policy_server/backends/inspect_agent.py`, where it passes
`wire_capture=False`.

Turning it on takes two small code edits in that file and one config setting,
on the machine that runs the policy server. Capture stays off unless the config
asks for it.

### Steps

1. In `src/colosseum_policy_server/backends/inspect_agent.py`, find where the
   agent is built (`self.agent = factory(..., wire_capture=False, ...)`) and pass
   the setting instead of `False`:

   ```python
   wire=wire, wire_capture=bool(settings.get("wire_capture", False)), **kwargs)
   ```

2. At the end of that same `try` block, after the Antigravity branch, start
   capture for the session:

   ```python
   if getattr(self.agent, "_capture", None) is not None:
       self.agent.on_trial_start("trial", 0, str(self.log_dir), self.log_id)
   ```

   Without this call the agent plugin never opens a capture file. The policy
   server's existing `on_trial_end` call closes it and writes
   `metadata.wire_capture` into the session record.

3. Add `wire_capture: true` next to `log_dir` in the policy-server runtime
   config. Use `backend.options.llm` for every LLM model, or one model's
   `backend_options` for just that model:

   ```yaml
   backend:
     name: auto
     options:
       llm:
         log_dir: agent-logs
         wire_capture: true
   ```

4. Restart the policy server and run a session. Its record
   `agent-logs/<id>.json` now has `metadata.wire_capture` pointing to
   `wire/<id>/trial-e0/calls.jsonl`. `extract_traces.py` picks it up
   automatically and fills the `thinking`, `call_time` and `response_s`
   columns.

To turn it off again, remove `wire_capture: true` or set it to `false`. The code
edits can stay: they do nothing while the setting is off.

### What shows up as thinking

Raw capture saves what the provider returns. Whether that includes readable
reasoning depends on the provider and on how the agent plugin calls it:

| Route | Readable thinking in the capture |
|---|---|
| Anthropic Messages API | Yes: `thinking` blocks (or `[redacted thinking]`) |
| OpenAI Responses API | No: the plugin asks only for encrypted reasoning, which cannot be read. Readable summaries would need a change in `inspect-robots-agent` to request a reasoning summary. |
| OpenAI-compatible chat relays (e.g. Grok, Gemini through a relay) | Only if the relay returns `reasoning_content` or `reasoning` |
| Gemini | Only if thought parts are returned |
| CLI routes (Claude Code login, Kiro / Amazon Ergo, Antigravity) | Whatever the CLI returns, often none |

Call times (`call_time`, `response_s`) are recorded on every route above, even
when no thinking is returned.

CaP-X models cannot be captured yet: the pinned `inspect-robots-capx` creates its
LLM clients without a capture hook.

### Before you turn it on

- **Size.** Each captured request holds the whole conversation so far. Camera
  frames are stored once each as PNG files under `wire/<id>/blobs/`, but a long
  session can still take hundreds of MB.
- **Content.** Captures hold the full prompts, robot notes and camera images of
  the scene. Treat them like the transcripts: keep them local and share them
  with care.
- **Keys.** API keys are not written. Only request bodies are recorded, and keys
  travel in headers.

These edits were checked against the policy server's own agent tests: 41
existing tests, plus a captured session and an off-by-default session, all
passed. In that run, the extractor showed the captured thinking next to each
note and tool call.

## Reading the output

- **Turn** counts the model's replies. **Step** is the robot control step it
  was answering. Without raw capture, step is the only per-action clock:
  step ÷ control rate (10 Hz on SO101) is robot time since the start, which
  leaves out the time spent waiting for the model. A move tool's result says how many steps it took
  (e.g. `executing move_joints over 14 steps`), and the next turn's step
  increases by that amount.
- Rows with a `result` like `ignored: one tool call per turn`, or an error, are
  tool calls the policy rejected. They did not move the robot.
- An empty transcript usually means the session ended before the model's first
  reply. The script reports these on stderr.
