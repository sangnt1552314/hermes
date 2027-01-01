# hermes

```
hermes/
├── .github/workflows/
│   └── filter-llm-traces.yml      runs restore_ and filter_llm_traces.py every 6 hours
└── support_tools/
    ├── upload_llm_traces.py       runs automatically on every station
    ├── restore_llm_traces.py      puts back what later uploads took out of traces
    ├── filter_llm_traces.py       keeps the traces of completed Router evals
    └── manual_extract_traces.py   run by hand to read traces
```

## upload_llm_traces.py

Runs on every station. It uploads each LLM trial's trace to a private Hugging
Face dataset (`robocolosseum-llm-traces`) every 2 minutes.

Set it up once per station:

1. Download the script into the folder that holds the policy server and client:

   ```
   <station folder>/
   ├── upload_llm_traces.py
   ├── robocolosseum-policy-server/
   └── robocolosseum-client/
   ```

   ```bash
   cd <station folder>
   curl -fsSLO https://raw.githubusercontent.com/sangnt1552314/hermes/master/support_tools/upload_llm_traces.py
   ```

2. Run it:

   ```bash
   python3 upload_llm_traces.py
   ```

   It installs a service that starts at every boot. It also turns on wire
   capture and readable reasoning (OpenAI reasoning summaries, Claude
   summarized thinking) in the policy server. The Hugging Face token comes from
   `tsang-key-network`.

3. **Restart the policy server.** Stop it and start it again the way you
   usually do. Until it restarts, it saves no reasoning and nothing is
   uploaded.

It updates itself: every 6 hours it downloads the newest version from this
repo's master branch and restarts with it. A station needs the manual steps
above only once, to get a version that does this (from 28 Dec 2026). Restart
the policy server when its log says `Wire capture hook put into`.

Check it:

```bash
systemctl --user status hermes-trace-upload.service    # is it running?
journalctl --user -u hermes-trace-upload.service -f    # follow its log (Ctrl-C to stop)
ls <station folder>/hermes/logs/                       # the same log, one file per start
```

The log says what it found, for example:

```
Policy Server logs: robocolosseum-policy-server/agent-logs
Client evals: robocolosseum-client/eval_runs (412 runs)
Policy Server environments (capture hook): /home/<user>/miniconda3/envs/colosseum-policy
```

It finds these itself, by searching the station folder (any repo names, any
folder the client or policy server was started from, folders set in their
configs) and conda for a Python environment with the policy server. If
something is elsewhere, give it at setup; the service keeps it:

```bash
python3 upload_llm_traces.py --agent-logs /data/agent-logs --eval-runs /data/eval_runs --policy-venv ~/envs/policy
```

If it says `Client evals: none found`, traces go up without their eval.

Nothing in the dataset is ever removed or replaced with less. Each trace
stays in the folder it was first uploaded to and goes up again only to add
something, such as its eval's outcome. If a station deletes an eval recording
to free its disk, the copy on Hugging Face keeps its eval and timing. New
folders end with the start of the trace's ID, so stations never write the same
folder. Stations upload at most 100 traces at a time: the trace files first,
then the index in a commit of its own, merged with other stations' rows if they
commit at the same time.

When you update the script on a station, it uploads all its traces once more;
only the index changes, so this is quick.

After the policy server restarts, its output shows a line starting with
`[hermes] wire capture and readable reasoning on`.

Turn wire capture and readable reasoning off, or back on, then restart the
policy server:

```bash
python3 upload_llm_traces.py --capture off
python3 upload_llm_traces.py --capture on
```

## restore_llm_traces.py

The Client deletes evals left untouched for 7 days, and uploaders older than
fe49850 then upload those traces again without their eval and timing. This
puts back, from the raw dataset's git history, what each trace had before:
nothing is deleted or replaced. The workflow runs it before the filter.

```bash
python3 support_tools/restore_llm_traces.py            # count what it would restore
python3 support_tools/restore_llm_traces.py --apply    # restore it
```

## filter_llm_traces.py

Copies the traces that belong to a completed Router eval into a second private
dataset (the raw dataset's name plus `-filtered`), as
`<robot>/<model>/<date>_<time>_ev-xxxxxxxx_<side>/`, with the Router's result
in each trace's `eval.json`. GitHub Actions runs it every 6
hours. Each run copies only what is new.

Its settings are repo secrets (`HF_TOKEN`, `RAW_TRACES_REPO`,
`ROUTER_EXPORT_URL`, `ROUTER_EXPORT_TOKEN`). Run by hand, it reads them from
`hermes/.env`, which git ignores.

```bash
gh workflow run filter-llm-traces.yml                   # run it now
python3 support_tools/filter_llm_traces.py --dry-run     # match only; tables go to ./filtered-preview
```

To change how often it runs, edit the `cron:` line in
`.github/workflows/filter-llm-traces.yml` (UTC).

## manual_extract_traces.py

Prints what each model saw, said and did, from a policy server's `agent-logs/`
folder.

```bash
python3 manual_extract_traces.py agent-logs | less
python3 manual_extract_traces.py agent-logs -f html -o traces.html
```
