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

Set it up once per station. Download the script into the folder that holds the
policy server and client, then run it:

```
<station folder>/
├── upload_llm_traces.py
├── robocolosseum-policy-server/
└── robocolosseum-client/
```

```bash
cd <station folder>
curl -fsSLO https://raw.githubusercontent.com/sangnt1552314/hermes/master/support_tools/upload_llm_traces.py
python3 upload_llm_traces.py
```

That's all: it installs a service that starts at every boot. The Hugging Face
token comes from `tsang-key-network`.

It also turns on wire capture and readable reasoning (OpenAI reasoning
summaries, Claude summarized thinking) in the policy server. Restart the policy
server once for this to take effect.

Check it:

```bash
systemctl --user status hermes-trace-upload.service
```

Turn wire capture and readable reasoning off, or back on:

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
