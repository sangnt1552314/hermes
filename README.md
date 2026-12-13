# hermes

```
hermes/
└── support_tools/
    ├── upload_llm_traces.py       runs automatically on every station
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

To update the script later, repeat all three steps.

Check it:

```bash
systemctl --user status hermes-trace-upload.service    # is it running?
journalctl --user -u hermes-trace-upload.service -f    # follow its log (Ctrl-C to stop)
ls <station folder>/hermes/logs/                       # the same log, one file per start
```

After the policy server restarts, its output shows a line starting with
`[hermes] wire capture and readable reasoning on`.

Turn wire capture and readable reasoning off, or back on, then restart the
policy server:

```bash
python3 upload_llm_traces.py --capture off
python3 upload_llm_traces.py --capture on
```

## manual_extract_traces.py

Prints what each model saw, said and did, from a policy server's `agent-logs/`
folder.

```bash
python3 manual_extract_traces.py agent-logs | less
python3 manual_extract_traces.py agent-logs -f html -o traces.html
```
