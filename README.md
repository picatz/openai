# OpenAI [![Go Reference](https://pkg.go.dev/badge/github.com/picatz/openai.svg)](https://pkg.go.dev/github.com/picatz/openai) [![License: MPL 2.0](https://img.shields.io/badge/License-MPL_2.0-brightgreen.svg)](https://opensource.org/licenses/MPL-2.0)

An unofficial CLI and collection of Go packages for working with OpenAI and compatible endpoints.

- [Chat in the terminal](#interactive-chat-and-local-sessions) with a hosted or local model. Search saved conversations, resume a session, or fork just the last few exchanges.
- [Compose shell commands](#compose-commands-with-pipes) with stdin and JSON output, or [try the CLI offline](#try-the-cli-offline) without an API key.
- [Use local Dots](#dots) to keep separate instructions and history for recurring tasks and check on background runs.
- In Go, [wait for a background response](hosted), [decode structured output](structured), [handle function calls](toolcall), or [drive the Codex CLI](codex/README.md).

## Install

This project and the [official OpenAI CLI](https://developers.openai.com/api/docs/libraries/openai-cli) both install an executable named `openai` and use different command syntax. Use `openai --version` to confirm which CLI is on your PATH. `openai version -o json` reports the module, version, available revision, Go runtime and target platform without reading API credentials.

Requires Go 1.27.1 or newer. If you want this project to provide the `openai` command, run

```sh
go install github.com/picatz/openai/cmd/openai@latest
```

If you already use the official CLI, build this one under a separate name from a checkout of this repository. Substitute `./picatz-openai` for `openai` in the examples below.

```sh
go build -o ./picatz-openai ./cmd/openai
./picatz-openai chat --temporary
```

For API commands, set `OPENAI_API_KEY` in your environment. Obtain a key from the [OpenAI platform](https://platform.openai.com/). Requests use your account and may incur API charges. Never commit keys or paste them into bug reports. `openai codex` uses the separately installed Codex CLI's authentication.

To prepare native binaries from a clean tag on Linux, run `scripts/dist.sh ../openai-dist` with a new directory outside the checkout. This builds Linux, macOS and Windows for amd64 and arm64, including the Git revision, license and SHA-256 checksums. Verify with `(cd ../openai-dist && sha256sum -c SHA256SUMS)`. Checksums detect corruption. They do not authenticate the publisher. Nothing is uploaded.

### WebAssembly

From a checkout, build the CLI for a JavaScript host with Go’s matching `wasm_exec.js` runtime.

```sh
GOOS=js GOARCH=wasm go build -o openai.wasm ./cmd/openai
```

Use `responses`, `chat`, `models` or `decisions` with a prompt argument or stdin. The host supplies arguments, environment and I/O. Browser requests use Fetch and require an endpoint that permits the origin. Keep long-lived API keys on a server and use a trusted, authenticated proxy with `--base-url`. Never embed a secret in browser code.

CI runs the command tests in Node with simulated HTTP responses. It also checks compilation for `GOOS=wasip1 GOARCH=wasm`. Standard WASI Preview 1 lacks outbound HTTP. Use native builds for filesystem sessions, background work, Live, ChatGPT sign-in and Codex.

Hosts with IndexedDB also support `dots create`, `dots list`, `dots inspect` and `dots chat`. Each Dot stores its instructions, prompts, replies and settings in the origin’s `picatz-openai` database. Other scripts on the same origin can read them. Use a trusted, dedicated origin. Preview removal of a single Dot with `dots delete NAME` and confirm with the exact flags from the preview. Private browsing and storage eviction can discard it. A Dot requires its original API endpoint. Concurrent changes reject a stale save and return the unsaved reply with a nonzero exit status. Ordinary one-shot prompts remain stateless.

Run the [browser example](examples/browser/index.html) from a checkout. It starts two workers with simulated replies and verifies that exactly one concurrent save succeeds. It creates a fresh test Dot each time. Serve only the example directory.

```sh
GOOS=js GOARCH=wasm go build -o examples/browser/openai.wasm ./cmd/openai
cp "$(go env GOROOT)/lib/wasm/wasm_exec.js" examples/browser/
python3 -m http.server 8080 --bind 127.0.0.1 --directory examples/browser
```

Open `http://127.0.0.1:8080/` and select **Run checks**. For automation, run `go test -tags=browser -count=1 ./examples/browser` after building and copying the runtime. Set `CHROME_BIN` if the executable is not named `google-chrome`.

## Try the CLI offline

Run this from the repository root. On Windows use `picatz-openai.exe` in both commands.

```sh
go build -o ./picatz-openai ./cmd/openai
go run ./examples/offline ./picatz-openai
```

The [example](examples/offline/main.go) starts a temporary loopback API, runs diagnostics and model discovery under a dedicated profile, submits a two-turn Dot, checks the final reply and reports storage usage. It uses synthetic credentials and isolated history, prints the commands and JSON result, then cleans up. A successful run exits with code zero. No paid API calls or installed model are required.

## Compose commands with pipes

Use `openai responses create "prompt"` or `openai -- "prompt"` for positional text. Bare `openai` and `openai responses` still accept piped input or open interactive chat. Both now reject unrecognized commands before making a request. Put flags before `--`.


Use stdin for input, stdout for results, and `-o json` for structured output. For example, extract a ticket locally and send only its text for classification. In Bash, enable `pipefail` so a failed stage fails the pipeline.

```bash
set -o pipefail
jq -er '.ticket | select(type == "string")' < issue.json |
  openai decisions batch --questions examples/decisions/questions.json -o json |
  jq '.answers[] | {name, type, choice, probability, score}'
```

Keep permission checks and retries in your script or Go application. Treat model output as data and review any action before granting access.

For automation, put `--json-errors` before the command. On failure the final stderr line is redacted JSON such as `{"error":"rate_limit","exit":5}`. Stdout keeps its usual format. In this mode the exit codes are 2 for flag parsing or unknown prompt commands, 3 for SDK authentication errors, 4 for forbidden requests, 5 for rate limits, 6 for other SDK API errors, 124 for timeouts, 130 for cancellation and 1 for other failures. Earlier diagnostics from commands and subprocesses can still be plain text.

## ChatGPT workspace access reviews

Use the same workspace UUID and a dedicated ChatGPT admin key with `chatgpt.enterprise.user.read` for active members or `chatgpt.enterprise.directory.read` for groups and membership.

```sh
openai workspace users list -o json
openai workspace invites list -o json
openai workspace service-accounts list -o json
openai workspace groups list
openai workspace groups members "$group_id"
```

Service account inventory requires `chatgpt.enterprise.service_account.read` and only requests identity and activation metadata.

Workspace invitations require `chatgpt.enterprise.invite.read`. The eventually consistent list covers pending, expired and attributable accepted invitations.

The user list excludes inactive users and service accounts. Check group membership separately for group managers and deactivated members. Keep these results private. Pass `next` as `--page` on the same command while `has_more` is true. The CLI translates between user IDs and directory cursors.

With `chatgpt.enterprise.usage_limit.read`, `openai workspace limits -o json` shows default monthly user caps. Prefer the exact `limit_amount` over the legacy credit equivalent. An absent default differs from an explicit unlimited cap. Group and user overrides can change the effective cap. Use `openai workspace limits --user USER_ID` with an ID from `workspace users list` to see current usage, the effective cap and any expiry. Text output prefers native billing units. Use `-o json` for the compatibility amounts too.

### Workspace activity

Use `openai workspace usage --from 2026-01-01 --until 2026-02-01` with `enterprise.analytics.usage.read`. The unified Daily Usage API returns workspace-wide aggregates from the first UTC day through the day before the end date. Text columns are date, client, chats started and messages sent (Codex threads and turns). JSON includes totals and available billing fields. Supply `next_page` as `--page` while `has_more` is true. In Go use `workspace.Admin.Usage`.

## Personal ChatGPT Dots

Use the native CLI or the [workspace Go package](workspace) for [ChatGPT Admin API](https://chatgpt.com/public/admin/api-reference) operations. Local `openai dots` conversations remain on your device. The commands below manage real personal Dots in the selected ChatGPT workspace.

Set `CHATGPT_WORKSPACE_ID` to the workspace UUID or use `--workspace`. Supply a workspace-scoped `CHATGPT_ADMIN_KEY` via a secret manager. Listing and inspection require `chatgpt.enterprise.dot.read`. Administrator holds require `chatgpt.enterprise.dot.write`. These credentials are separate from Platform admin keys and ChatGPT plan login. Remove custom API endpoint overrides before using workspace commands.

```sh
openai workspace dots list --limit 20 -o json
openai workspace dots get "$dot_id"
openai workspace dots pause "$dot_id"
openai workspace dots resume "$dot_id"
```

Pause and resume preview locally. Add `--apply` to submit a change. A pause prevents the owner from resuming the Dot. Releasing a hold may leave it paused by its owner. Check the returned status. If a request times out, check the Dot before retrying. The Admin API audits requests.

Keep full Dot IDs intact. Even an empty page can have `has_more: true`. Continue with `--page` set to `next` and the same limit. The catalog is eventually consistent. Use `get` to check a specific Dot. A null status means unavailable.

### Message your own ChatGPT Dot

Connect [email in your Dot profile](https://learn.chatgpt.com/docs/dots/channels#email) if available. Set `CHATGPT_DOT_EMAIL` to its address at `dotmail.com` or your workspace subdomain. Draft a request locally without an admin key.

```sh
openai workspace dots draft --subject "Weekly brief" "Summarize my open decisions." > brief.eml
```

Review the draft and send it from the email address associated with your ChatGPT account. The CLI never sends mail or verifies mailbox ownership. Use stdin for private input and protect saved drafts. Use `-o json` for an unsent message object. Configure rules, channels, apps and computer access in [your Dot profile](https://learn.chatgpt.com/docs/dots/controls).

## Published Workspace Agents

Use the [Workspace Agents API](https://developers.openai.com/workspace-agents/trigger-runs) for an agent with a published API trigger. Supply its [access token](https://developers.openai.com/workspace-agents/authentication) in `AGENT_ACCESS_TOKEN`. A personal Dot ID cannot be used as a trigger.

```console
openai workspace agents trigger "$trigger_id" "Summarize this week's changes"
openai workspace agents trigger "$trigger_id" --apply --idempotency-key "$event_id" -o json < request.txt
openai workspace agents status "$trigger_id" "$run_id"
openai workspace agents wait "$trigger_id" "$run_id" --timeout 10m -o json
```

Preview is offline. Applying can consume credits and run the agent's configured tools. Use a unique event ID per submission and reuse it only to retry that event. Set `--conversation-key` to continue a thread. Save the returned `agent_trigger_run_id` for beta status checks. Open the conversation URL in ChatGPT to read the reply or handle a suspended run.

For scripts, `wait` checks immediately and every five seconds. It prints the final observed run and exits successfully only for `completed`. A suspended, failed or unfamiliar state stops polling with a nonzero exit. A timeout stops local polling and leaves the remote run alone. Repeat with the same IDs to resume waiting.

## API organization inventory

Provide `OPENAI_ADMIN_KEY` through a secret manager for these native, read-only commands. They require the standard API endpoint, refuse redirects and use separate credentials from inference and ChatGPT sign-in. These commands cover API organizations. They do not administer ChatGPT Enterprise workspaces.

```sh
openai org projects list --include-archived --limit 50
openai org users list -o json
openai org invites list -o json
openai org users list --after user_123
openai org users list --project "$project_id"
openai org identity-providers list
```

Use `--project` to check project roles separately from organization roles. Identity providers show which workload issuers are enabled. For that list use the last returned provider ID as the next `--after` value.

Each call fetches one page of 1–100 items. For users, invitations and projects, check `has_more` and pass `last_id` as the next `--after` value. Treat output as private, especially user email addresses. Avoid exporting admin credentials into a long-lived shell or worker.

### API costs and hard spend limits

Use the same API organization admin credential. These read-only commands show API costs and enforcement separately from ChatGPT seat billing and workspace usage allowances.

```sh
openai org costs --from 2026-01-01 --until 2026-02-01 --group-by project_id
openai org costs --from 2026-01-01 --project "$project_id" --group-by line_item -o json
openai org spend-limit
openai org spend-alerts list --project "$project_id"
openai org usage --from 2026-01-01 --project "$project_id"
```

Usage shows daily completion metrics by project and model. The last three columns are request count, input tokens and output tokens. Spend alerts are notifications and their thresholds are in cents. Omit `--project` for organization alerts. JSON may include private notification addresses.

Dates are UTC with an inclusive start and exclusive end. Each page covers up to 31 daily buckets. Text rows contain day, amount, currency, project and line item, separated by tabs. Ungrouped fields can be empty. JSON preserves the API response. When `has_more` is true, repeat the query with `--page "$next_page"`. The spend limit is a monthly threshold, separate from accrued cost. JSON keeps the threshold in cents and text displays dollars.

## Remote API files

Use the Files API on the selected endpoint. Local `sessions files` and `dots files` use separate storage. Native commands support `--profile`.

```sh
openai files list --purpose batch --limit 20 -o json
openai files get "$id"
openai files read "$id" | jq -c .
openai files download "$id" --file results.jsonl
```

List prints one page of tab-separated ID, bytes, purpose and filename. Use `--after ID` with the last ID to continue. JSON preserves the server's pagination fields. Read and download stream the same raw bytes (up to 512 MiB) when the provider allows content access. Avoid printing untrusted bytes to a terminal. Native `--file` publishes a complete download in a trusted directory without replacing an existing file. It requires hard link support.

Native `openai files upload --file data.jsonl --purpose batch` streams a regular file up to 512 MiB using its basename unless overridden with `--name`. Keep the source unchanged during upload. Without `--file`, upload reads binary stdin (up to 16 MiB) and prints the ID, or metadata with `-o json`. The name is a label. Upload sends data to the selected API project and may incur storage charges. Files can persist until deleted. Check the preview carefully since deleting a file also removes it from vector stores.

```sh
id=$(openai files upload --name notes.txt < notes.txt)
openai files delete "$id"           # preview only
openai files delete "$id" --apply   # permanent
```

### Batch processing

Supply JSONL with a unique `custom_id` and the same request URL on every line. Submission uses a 24-hour window and defaults to `/v1/responses`. Set `--endpoint` for other supported request paths. Use the same profile throughout.

```sh
file=$(openai files upload --purpose batch --file requests.jsonl) || exit 1
batch=$(openai batches submit "$file") || exit 1
openai batches list
openai batches get "$batch" -o json
# Once available, download each output_file_id or error_file_id
openai files download "$output_file_id" --file results.jsonl
```

Join results by `custom_id` because output order can differ. Text columns are batch ID, status, output file ID and error file ID. Use `batches cancel ID` to request cancellation. Completed requests can still incur charges.

## Discover API models

```sh
openai models list
openai models get gpt-4o -o json
openai models check --through 2027-03-01 -o json
openai models list --base-url http://localhost:11434/v1
```

These read-only calls use the selected API endpoint. Set credentials appropriate for that endpoint before switching. The table shows ownership and announced shutdown dates where available. JSON preserves provider-specific fields. For ChatGPT plan models use `openai auth models`.

Use `models check [id]` to check the selected model through today (UTC) or an explicit date. An announced shutdown on or before that date exits nonzero. A missing `shutdown_date` also exits nonzero with status `unknown`. An explicit null means `unannounced`. This checks published metadata only. It cannot guarantee access or future availability.

## Offline diagnostics

```sh
openai doctor
openai doctor --require api-key,endpoint -o json
```

Doctor checks local configuration without contacting a service, running Codex or creating files. It omits account names, URLs, paths and credentials. A broken configuration or unmet requirement returns a nonzero exit status. Missing optional tools and sign-ins are informational. Agents can parse stdout as a JSON object with `ok` and `checks` even when a check fails. Each check has a stable `name`, a `status` and a human-readable `message`. Check names are listed in `doctor --help`.

## Short-lived credentials for automation

For an enrolled workload with a service account binding, `openai auth workload-token` exchanges one projected token at `https://auth.openai.com/oauth/token`. Select `id` for an OIDC ID token or `jwt` for a projected service account JWT, according to your issuer. Use the audience configured for the provider. A ChatGPT login or Codex session is separate.

```sh
openai auth workload-token --identity-provider "$provider_id" \
  --service-account "$account_id" --subject-type jwt \
  < "$projected_token_file" | trusted-consumer
```

Replace `trusted-consumer` with a program that accepts a bearer token on stdin. Both streams contain secrets. Disable tracing, avoid logs and check pipeline failures. The command refuses terminals and writes only a short-lived access token and newline on success. It does not store or refresh credentials. Go callers can use [workload.Config.Exchange](workload/exchange.go). For long-running applications use the Go SDK's `option.WithWorkloadIdentity` for refresh.

## ChatGPT sign-in

Run `openai auth login` and open the short-lived link in a browser on the same computer. Eligible users can grant [ChatGPT plan access](https://developers.openai.com/siwc/token-sharing-open-source/). To keep separate registrations, supply a local label such as `openai auth login work`. The default label is `default`.

`openai auth status -o json` reports local account state and API key presence without contacting a server. It cannot verify current eligibility. `openai auth logout [name]` attempts remote revocation and removes the local tokens, retaining the registration for later sign-in. This leaves standalone Codex and API keys alone.

Use `openai auth models [name]` to find a model slug, then select that account explicitly. Replace `MODEL` with a slug from the list.

```sh
openai auth login
openai auth models
openai responses create --chatgpt default --model MODEL 'Explain Go contexts'
openai dots create editor --chatgpt default --model MODEL --instructions 'Edit for clarity.'
openai dots chat editor --chatgpt default
```

`--chatgpt NAME` uses [ChatGPT plan usage](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference/) for streaming Responses with server storage disabled. It never falls back to an API key. Each registration has separate local history. Include the flag when listing or resuming its Dots and sessions. Omit it to keep using the usual API credentials. Custom endpoints, Chat Completions, Live, Decisions, image and audio commands are outside this flow. Codex keeps its own sign-in.

Credentials are stored unencrypted in `picatz-openai/chatgpt/accounts.json` under the OS user configuration directory, with owner-only permissions on Unix. Protect this file and keep it out of synced folders and source control. Never share sign-in links.

## Responses function calls

Use [toolcall.Parse and toolcall.Output](toolcall/call.go) in Go, or process one item at a time with the offline CLI. This example uses [a sample call](examples/tools/call.json) and `jq`.

```sh
openai tools arguments extract_notes --call-id call_example < examples/tools/call.json | jq -er '.notes'
printf '%s' 'Release Friday' | openai tools output call_example
```

Choose the expected name and optional `--call-id` in trusted code. In Go, `toolcall.Decode[T]` decodes directly into a struct and rejects unknown fields. Validate required values and handle duplicate calls in your application. Check the arguments and permissions before performing an action. The output command preserves stdin text, including trailing newlines. Use the original call ID when returning a result. Neither command executes tools or submits data.

To answer one `read_file` call, choose the conversation, label and expected call ID in trusted code. The only accepted argument is `{"name":"notes.md"}`. The CLI prints a JSON `function_call_output` without sending it or modifying history. Review the result before forwarding it. This grants no worker access. The Go equivalent is `toolcall.ReadFile(call, expectedID, label, text)`.

```sh
openai dots files answer editor notes.md --call-id call_example < examples/tools/read-file.json
```

### Share one saved file over MCP

Configure a trusted MCP host to run the native binary with these arguments as a foreground stdio server.

```sh
openai dots files serve editor notes.md
openai sessions files serve "$session_id" notes.md
```

This grants repeated reads of the selected snapshot until the process exits. The server loads it once. Stop the process to revoke access, even after deleting or replacing the file. The host can retain or forward the text. Treat content as untrusted input. The peer gets one `read_file` tool with one permitted `name`. No directory access, network listener, command execution or background worker is involved. In Go use `toolcall.ServeSnapshot(ctx, in, out, label, text)` with dedicated streams.

## Responses

With a terminal attached, `openai` or `openai responses chat` opens the Bubble Tea v2 Responses chat. `openai chat` opens the same interface using Chat Completions. One-shot commands and piped input use plain stdout without terminal control sequences:

```sh
openai responses create 'Explain Go contexts'
printf 'Explain Go contexts' | openai
cat question.txt | openai responses create -
openai responses create 'Explain Go contexts' --stream
openai responses create 'Explain Go contexts' --events | jq -c '.type'
openai responses create 'Explain Go contexts' --output json
openai responses create 'Explain Go contexts' --stream --output json
openai responses get resp_123 --output json
openai responses delete resp_123          # local preview, no request
openai responses delete resp_123 --apply  # permanent
```

`--stream` prints text deltas as they arrive. With `--output json`, it emits one complete API response after successful completion, including usage and response ID. Failures go to stderr with a nonzero exit code; canceled commands exit with code 130. A truncated, failed, or incomplete stream is an error, even if partial text has already reached stdout.

For [streaming events](https://developers.openai.com/api/docs/guides/streaming-responses), `--events` emits one JSON object per SDK event, including tool arguments and the terminal response. It implies streaming and is independent of `--stream -o json`, which prints only the completed response. Treat event logs as private. Check the exit status (use `pipefail` in Bash) before trusting partial output.

One-shot creation sets `store: false`. Retrieval requires an available response ID. Web search is off by default for one-shot requests; add `--web-search` to enable it. The new interactive Responses chat also uses `store: false`, keeps native output items for same-endpoint replay, and only enables web search when requested.

### Structured output

```sh
openai responses create --schema examples/structured/summary.json "Summarize the following text..." | jq -r .summary
```

A native one-shot request sends the schema to the endpoint and emits only the resulting JSON object. Streaming, sessions and web search are unavailable in this mode. Refusals, incomplete responses and invalid JSON fail without printing partial output. The provider enforces the JSON Schema subset. Validate business constraints locally before acting on any result.

In Go, pass a schema from `structured.ReadSchema(r)` to `structured.Generate[Summary](ctx, &client.Responses, model, prompt, schema)`. A tagged struct rejects unknown fields. Check required values separately.

If you already have a response from the SDK or [hosted.Wait](hosted), use [structured.Decode](structured) without another API call. Check `errors.Is(err, structured.ErrRefused)` for refusals. For `structured.ErrNotCompleted`, inspect the response status.

### Hosted background responses

Use [background mode](https://developers.openai.com/api/docs/guides/background) with an API project. The server continues working when your terminal closes. Keep the returned ID and use the same endpoint and project to retrieve it. No local worker runs.

```sh
id=$(openai responses submit 'Review this schedule for conflicts')
openai responses get "$id" -o json
openai responses wait "$id" --wait-timeout 30m
# If you want to stop a pending request
openai responses cancel "$id"
```

`responses wait` polls with increasing delays up to ten seconds. Interrupting it leaves the request running. JSON mode prints the terminal response even for failed, incomplete or cancelled work and exits nonzero for those states. In Go, `hosted.Wait(ctx, &client.Responses, id)` returns the terminal response for the caller to inspect.

Submission returns the ID on acceptance. Use `-o json` for the full response. Check `.status` while polling, with a delay between requests. `queued` and `in_progress` are pending. Cancellation can race completion and charges may still apply. Background mode temporarily retains request and response data even with the CLI's `store: false`. Retrieve the result promptly.

For resumable JSON Lines, start with `openai responses submit --events "prompt"`. Record the response ID and last processed event's `sequence_number`. After a disconnect, run `openai responses watch "$id" --after "$sequence"` against the same project. Omit `--after` to read from the beginning. Keepalive counters are not resume positions.

For [persistent reasoning](https://developers.openai.com/api/docs/guides/persistent-reasoning) in beta, add `--persistent --model gpt-6.3-astra` to `responses submit`. This explicitly requests the hosted clock tool and a 24-hour deadline with no reasoning effort override. Check access and costs first. The deadline is not a spending cap. Neither command uses ChatGPT plan credentials.

**Migration:** `responses get` now retrieves a response by ID. To generate a response from a prompt, replace the old `responses get 'prompt'` form with `responses create 'prompt'`. The removed Assistants commands have been deprecated in favor of Responses.

## Verify webhooks offline

Give a native process the endpoint's `OPENAI_WEBHOOK_SECRET` from a secret manager. Map only the three [webhook headers](https://developers.openai.com/api/docs/guides/webhooks) from each request. Supply the original bytes (up to 16 MiB) before parsing or reformatting.

```sh
OPENAI_WEBHOOK_ID="$webhook_id" \
OPENAI_WEBHOOK_TIMESTAMP="$webhook_timestamp" \
OPENAI_WEBHOOK_SIGNATURE="$webhook_signature" \
openai webhooks verify < body.json
```

The SDK checks the signature and a five-minute timestamp window. Success writes the original JSON object. On failure stdout stays empty. Check the exit status and deduplicate by verified webhook ID before acting. For a Go HTTP handler use the SDK's `client.Webhooks.Unwrap(body, r.Header)` directly.

## Configuration

HTTP API commands use the SDK client configuration below. Live uses a separate WebSocket client with its own model and session settings.

- `OPENAI_API_KEY`: API authentication
- `OPENAI_MODEL` or `--model`: text model (default `gpt-4o`, retained for compatibility)
- `OPENAI_BASE_URL` or `--base-url`: alternate API base URL
- `OPENAI_API_URL`: supported legacy base URL alias, only used when `OPENAI_BASE_URL` is absent
- `OPENAI_ORG_ID` and `OPENAI_PROJECT_ID`: SDK organization/project options
- `--timeout`: HTTP API request timeout (default `2m`; `0` disables it). Live uses `--duration` instead.

Flags take precedence over environment variables. The image command has its own image-model flag. `--help` and shell completion do not require credentials.

### Named API profiles

Use a native profile to keep a local endpoint separate from your default API key and history. Pick a stable name starting with a lowercase letter and using up to 32 lowercase letters or digits.

```sh
export OPENAI_PROFILE_LAB_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_PROFILE_LAB_MODEL=local-model
openai doctor --profile lab --require endpoint
openai models list --profile lab
openai chat --profile lab 'Explain this compiler error'
openai dots create editor --profile lab
openai dots list --profile lab
openai storage inspect --profile lab
```

Set `OPENAI_PROFILE_LAB_API_KEY`, `OPENAI_PROFILE_LAB_ORG_ID` and `OPENAI_PROFILE_LAB_PROJECT_ID` only when needed. Use a secret manager for keys. Without a profile key the request is anonymous. Profiles ignore the default key, custom headers, endpoint and project. The endpoint is required, uses HTTPS outside loopback and cannot be overridden with `--base-url`. Explicit `--model` takes precedence over the profile text model.

Use the same profile on sessions, Dots and worker commands. Each name has its own history under `profiles/` in the history directory. Stop workers before rotating credentials. Use a fresh profile name for a different account. Live and other inference commands can use the same endpoint and credentials. ChatGPT plan login, Codex and admin commands have independent authentication.

### Cloud Responses endpoints

Use short-lived bearer credentials from your cloud tooling. These examples assume access to the model in the specified region or project. Each credential is assigned to one CLI invocation. The CLI does not refresh cloud credentials or perform AWS request signing.

[Amazon Bedrock Mantle](https://developers.openai.com/api/docs/guides/amazon-bedrock) uses a regional endpoint and prefixed model ID.

```sh
OPENAI_PROFILE_AWS_BASE_URL=https://bedrock-mantle.us-east-1.api.aws/openai/v1 \
OPENAI_PROFILE_AWS_MODEL=openai.gpt-6-luna \
OPENAI_PROFILE_AWS_API_KEY="${AWS_BEARER_TOKEN_BEDROCK:?}" \
openai responses create --profile aws 'Explain a Go context'
```

[Google Cloud](https://developers.openai.com/api/docs/guides/google-cloud) includes the trusted project ID in the endpoint path.

```sh
OPENAI_PROFILE_GCP_BASE_URL="https://aiplatform.googleapis.com/v1/projects/${PROJECT_ID:?}/locations/global/publishers/openai/v1" \
OPENAI_PROFILE_GCP_MODEL=gpt-6-luna \
OPENAI_PROFILE_GCP_API_KEY="${GOOGLE_CLOUD_ACCESS_TOKEN:?}" \
openai responses create --profile gcp 'Explain a Go context'
```

Check each provider's API coverage before using tools or storage commands.

### Chat Completions and local models

An OpenAI-compatible Chat Completions server can be selected with:

```sh
OPENAI_MODEL='your-local-model' OPENAI_BASE_URL='http://localhost:11434/v1/' openai chat
```

Responses support depends on the chosen server. Both `openai chat 'prompt'` and `openai responses create 'prompt'` accept piped input, text/JSON output, and streaming. There is no automatic fallback or translation between the two APIs. Chat `--stream --output json` emits a normalized `{id,text,usage}` result; nonstream JSON preserves the full API response. Tool calls in the text-only Chat interface are rejected explicitly.

## Images

`openai image` defaults to `gpt-image-2`. Text output uses a data URL for base64 images and keeps ordinary URLs from compatible servers. Data URLs can be large. To save a single PNG with `jq` and GNU `base64`, run

```sh
openai image 'A lighthouse in fog' --output json | jq -er '.data[0].b64_json' | base64 --decode > lighthouse.png
```

Use `--model`, `--quality`, `--size`, and `--n` to override generation settings. Describe the style in the prompt for GPT Image. The `--style` flag is for legacy providers. Explicit `--model dall-e-3` keeps the old HD, vivid, 1792×1024 defaults on servers that still support it.

## Dots

A Dot is a named conversation with saved instructions, model and history. Create it once, then continue from a terminal, a script or a pipe.

```sh
openai dots create editor --instructions 'Edit for clarity. Preserve technical terms.'
printf 'Our system has the ability to retry.' | openai dots chat editor
openai dots chat editor 'Make it shorter' --stream
openai dots chat editor
openai dots list --output json
```

The default protocol is Responses. For a Chat Completions endpoint, use `--api chat`. For example, in a shell configured for a local server that needs no API key, run

```sh
unset OPENAI_API_KEY OPENAI_ORG_ID OPENAI_PROJECT_ID OPENAI_CUSTOM_HEADERS
export OPENAI_BASE_URL=http://localhost:11434/v1/
openai dots create local --api chat --model your-model
openai dots chat local 'What can you help me with?'
```

Creation and listing are local. Chat uses the saved model and requires the original endpoint via `--base-url` or the environment. Only configure credentials appropriate for that endpoint. Dots use the same streaming APIs as interactive chat. Each successful turn updates `dots/<name>.json` inside the history directory. Protect these files like private transcripts. Names start with a lowercase letter and allow lowercase letters, digits, hyphens and underscores up to 63 characters.

### Inspect and reuse settings

```sh
openai dots inspect editor -o json
openai dots create reviewer --from editor
openai dots create translator --from editor --instructions "Translate into Spanish."
openai dots create reviewer --instructions-stdin < instructions.txt
```

Inspection shows the endpoint, model, API, turn count, token usage and last update. Add `--instructions` to reveal the system prompt. A new Dot created with `--from` starts with fresh history and usage. It copies only the model, API and instructions, with explicit flags taking precedence. Select the same endpoint as the original.

### Background runs

```sh
openai dots create editor --instructions "Write concise release notes."
openai dots run editor "Draft notes from these changes..." --then "Check for unsupported claims and revise."
# Close the terminal. Later, in another shell:
openai dots runs editor
openai dots show             # latest run, including each completed reply
openai dots wait "$id"       # final answer on success, nonzero exit on failure
openai dots cancel "$id"     # stop a pending or active run
```

Copy the ID from `dots runs` in a new shell. Both `show` and `wait` default to the latest run. Use `-o json` for scripts. Pipe sensitive input on stdin to keep it out of shell history. Interrupting `wait` leaves the run alone.

Preview a run before submitting it. The preview validates the prompts locally and reports the endpoint, saved message count, revision, tools and limits without printing the prompts, writing a job or contacting the API.

```sh
openai dots run editor "Review this draft" --dry-run
# Substitute both values from the preview.
openai dots run editor "Review this draft" --if-revision 3 --if-created 2026-01-01T12:00:00Z
```

Use `--if-created` to reject a Dot replaced under the same name since preview. With `--if-revision`, the worker checks the revision before each request, accounting for its own successful turns. It stops on intervening edits. Without that flag, it uses the latest saved conversation. JSON previews expose `dot_created` and `revision`. A revision checks conversation state only. Callers remain responsible for keeping prompts, tool flags and endpoint settings consistent with their preview.

Each run makes one to eight model turns, in order, with a combined prompt limit of 1 MiB. Each successful turn updates the Dot before the next prompt. The whole run has a two-minute deadline by default (set `--timeout` up to 24h). Web search requires explicit `--web-search` with Responses. Runs have no shell or local file tools. Requests can incur charges, including requests cancelled after dispatch.

`dots run` starts a detached worker if needed. It processes queued runs one at a time and exits when idle. Use `--queue-only` to skip startup. A worker already running will still pick up the job.

```sh
openai daemon start          # stay running when idle
openai daemon status
openai daemon stop           # interrupt current work, leave queued runs pending
openai daemon serve --drain  # process pending work in the foreground and exit
```

Use the same history directory, endpoint, organization and project, or the same `--chatgpt NAME`, across commands. Detached workers inherit the environment at startup except for the OpenAI admin key, webhook secret and unused endpoint settings. ChatGPT workers also drop API keys, custom API headers and project and organization IDs. Stop a persistent worker before changing API keys. Keep the history directory private and trusted. It contains prompts, replies and pending work under `dot-runs/`. Use separate directories for separate API keys.

A worker survives closing the terminal while the machine and user session stay active. After reboot or forced exit, start a worker to process pending jobs. Interrupted runs are never retried automatically. Inspect saved replies and Dot history before resubmitting.

For a supervised worker, have the OS start `openai daemon serve` as your normal user. Submit with `dots run --queue-only` and let the supervisor handle restarts. Use the absolute path to this binary. Keep credentials out of command lines and service definitions.

- Linux systemd user unit — set `ExecStart=/absolute/path/openai daemon serve` and `Restart=on-failure`.
- macOS LaunchAgent — set `ProgramArguments` to the executable path, `daemon`, and `serve` as three strings. Enable `RunAtLoad`.
- Windows Task Scheduler — trigger at sign-in, set the program to the full path of `openai.exe`, and use arguments `daemon serve`. Disable the execution time limit for a persistent worker.

Check `openai daemon status -o json` in the same account and history directory. `running` reports worker ownership, `queued` counts waiting jobs, and `claimed` counts unfinished jobs already taken by a worker. If a claim outlives its worker, check `openai dots runs` for interruption details.

Preview expired logs with `openai dots prune editor --before 2025-01-01T00:00:00Z`. Omit the Dot name to include all Dots in this queue. Repeat with the same cutoff and `--apply` to permanently remove finished run metadata, prompts and replies. This leaves pending work and conversation history intact. If interrupted, rerun with the same cutoff.

## Interactive chat and local sessions

The responsive Bubble Tea v2 UI has a multiline composer, scrollback, request status, response IDs, token usage, and a local session picker.

- F1 shows shortcuts, turn count, visible text size, provider replay item count and local file count. Token usage is cumulative across requests. It does not measure the remaining context window.
- F2 forks a saved session with its initial instructions and latest exchange. The original stays intact. The new session saves after the next successful reply. Temporary chats and named Dots stay in place.
- Enter sends. Alt+Enter, Shift+Enter, or Ctrl+J adds a line.
- PgUp/PgDown scroll; Ctrl+Home/Ctrl+End jump to the beginning/end
- Ctrl+C cancels the current request and restores its draft; when idle it clears the draft or exits
- Ctrl+O opens sessions for the same API and endpoint. Press / to filter by title, model or ID, then use the arrows and Enter. Esc returns. Ctrl+N starts a new session. Send or clear an existing draft before switching.
- Ctrl+S retries a failed history save; Ctrl+Q quits (asks again before discarding a draft or an unsaved reply)

The UI saves successful turns locally under the OS configuration directory (`openai/sessions`). Use `--history-dir` to choose another directory or `--temporary` to disable saving. Files are created with owner-only permissions on Unix. Session history contains prompts and replies, so protect it as private data.

Responses sessions retain the full native output items, including unknown fields and encrypted reasoning when supplied, rather than rebuilding history from display text. Sessions are bound to their API and endpoint; the CLI refuses to send an existing session to another endpoint. No credentials are stored with sessions. A failed/canceled request does not append to saved history. Atomic writes and revision checks prevent silently overwriting another process's changes.

The same sessions work without the UI:

```sh
openai responses create 'Start a discussion' --session new
openai responses create 'Continue it' --session SESSION_ID
openai chat 'Start a local-model discussion' --session new --model your-model
openai sessions list
openai sessions list --ids-only --limit 5
openai sessions search "release notes" --ids-only
copy=$(openai sessions fork "$session_id" --last-turns 3)
openai responses create --session "$copy" "Continue from here"
openai sessions show SESSION_ID --output json
```

Search matches literal text in visible messages and instructions, ignoring case. It excludes file snapshots. Fork creates a new ID with the original model, endpoint and messages. Use `--last-turns N` to retain only the initial instructions and the latest N complete user and assistant exchanges. The original stays intact. Text already quoted in a retained message remains visible. It leaves provider replay state and usage behind. Add `--include-files` to copy snapshots, too.

Session titles include the beginning of the first prompt. Use `sessions list --ids-only` for scripts or shared terminals. It prints one ID per line or a JSON array with `-o json`. Add `--limit N` for the most recently updated sessions.

Text mode prints the saved session ID on stderr. Session mode JSON emits `{session_id,response_id,text,usage,saved}`. Resume with the original model, API command, and base URL. Only successful responses are committed; save failures report an error and leave the reply available in output/the UI. Provider support for native item replay varies; unsupported features surface as API errors, without silently stripping state or switching providers.

### Local text files

Use `--attach` to include an existing label with a prompt. The CLI sends a single user message containing JSON fields `prompt` and `files`. Treat file contents as untrusted input. This copies the text into conversation history and future replay, including exports. Removing a file later leaves previously sent messages intact. Background jobs also save this text with their input.

```sh
openai dots chat editor --attach notes.md "Summarize the open questions"
openai dots run editor --attach notes.md "Review the draft" --dry-run
openai responses create --session "$session_id" --attach notes.md "Summarize"
```


Save a snapshot under a label. No worker or API call is required. Use the same commands with `sessions files` and a session ID. Browser Dots use IndexedDB.

```sh
openai dots files add editor notes.md < notes.md
openai dots files list editor
openai dots files read editor notes.md
openai dots files delete editor notes.md    # preview, then repeat with the displayed flags
```

Labels are local names, never paths. Adding an existing label fails. Each record holds up to 32 UTF-8 files of at most 1 MiB each, subject to the 8 MiB total record limit including history. Adding or removing files changes the record revision. Clients predating file support cannot open a record while it holds files.

Files stay out of model requests and transcript exports unless you explicitly include their text in a message. Deleting the conversation also deletes its files. Save a separate copy of anything you need to keep. To send one file as the next message, pipe `openai dots files read editor notes.md | openai dots chat editor -`. Sent text becomes part of the transcript.

### Back up local transcripts

Native backups cover the selected endpoint in the current history and profile. Use `sessions backup` or `dots backup`. Each tar entry is a portable transcript. The archive is private but unencrypted. It excludes provider replay data, credentials, queued jobs and local snapshots unless you opt in to snapshots. Writes refuse existing destinations and abort on unreadable records. Pause edits for a consistent snapshot across records.

```sh
openai dots backup --file dots.tar --include-files
tar -tf dots.tar
tar -xOf dots.tar editor.json | openai dots import restored --include-files
```

### Move a transcript

Exported JSON contains the model, endpoint, API, instructions and visible messages. It omits credentials, provider replay items, account state, usage counters and run history. Treat the contents as private. Review instructions before importing someone else's transcript.

```sh
openai dots export editor --file editor.json
openai dots import editor-copy < editor.json
openai sessions export "$session_id" | openai sessions import
```

To move saved text files too, opt in on both ends. This includes **all** local snapshots in the private JSON. Inspect untrusted archives before importing. File labels stay inside the conversation and never become filesystem paths.

```sh
openai dots export editor --include-files | openai dots import copy --include-files
```

Native `dots export` and `sessions export` accept `--file PATH`. The CLI creates a private temporary file, then links it into place without replacing existing data. Use a trusted directory on a filesystem with hard link support. Omit `--file` for JSON on stdout.

Import creates a fresh ID for a session or requires an unused name for a Dot. Select the original endpoint. The file cannot change the destination. The same Dot format works with IndexedDB in browser hosts that supply stdin. Transcripts are limited to 8 MiB.

To remove a local transcript, preview with `openai sessions delete ID` or `openai dots delete NAME`. Repeat with `--apply --if-revision N` using the displayed revision. Dots also require `--if-created TIMESTAMP` from the preview so an old confirmation cannot remove a replacement with the same name and revision. Export first if you want a backup. This does not cancel work, remove separate run logs or delete remote data. Stop any older worker before upgrading.

### Inspect local storage

When individual records are unreadable, `sessions list` and `dots list` still emit healthy records and exit nonzero to flag incomplete results. The session picker remains usable.

Run `openai storage check -o json` to check whether saved sessions and Dots can be loaded. It reports counts, continues past damaged records, and exits nonzero on failure. Add `--details` for relative paths or `--profile NAME` to narrow the scan. It skips symlinks and run logs. Back up the directory before repairs. You can export a healthy session by ID even if another file prevents listing.


`openai storage inspect` reports file counts and logical bytes in the selected history directory, including its ChatGPT accounts and API profiles. Use `--profile NAME` to count a single API profile even if its endpoint is no longer configured. Use `--history-dir` to select another root and `-o json` for scripts. It counts regular files by location and extension without reading their contents. It skips symlinks and excludes credentials, browser storage and legacy caches. A missing directory reports zero usage.

### Recover older Pebble chat history

Close older clients and back up `~/.openai-cli-chat-pebble-storage-cache`. From a checkout, run the separate read-only exporter with the original trusted API endpoint. It creates a new private directory and never overwrites an existing one.

```sh
(cd tools/pebble-export && go run . --endpoint https://api.openai.com/v1 --out "$HOME/openai-recovered")
# Inspect each transcript privately before importing it.
openai sessions import < "$HOME/openai-recovered/turn-00000001.json"
```

The old cache did not reliably separate accounts, endpoints or conversations. Each file contains a single saved text turn with its model. Check which turns belong to the selected endpoint before using them. Keep the original cache until you have verified the results. An interrupted export can leave a partial directory. Choose a fresh destination to retry.

## Codex

Run a foreground turn with a separately installed and authenticated [Codex CLI](https://github.com/openai/codex):

```sh
openai codex exec 'Summarize this repository'
cat question.txt | openai codex exec -
openai codex exec --cd ./project --timeout 5m --output json 'Explain the test layout'
openai codex exec --resume THREAD_ID 'Explain the next step'
```

Text output is the final response; JSON includes `thread_id`, `final_response`, and `usage`. Codex selects its model unless you pass `--model`. Its configured permissions are unchanged. This non-interactive command cannot answer approval requests. See the [CLI guide](docs/codex-cli.md) for input, configuration, deadlines, and limitations. Runs may incur charges.

The [`codex` package](codex/README.md) wraps `codex exec --json`, with resumable threads, structured output, cancellation, and forward-compatible events. It requires a separately installed Codex CLI. See the package guide for permission options, compatibility scope, and stream cleanup.

## Development and verification

```sh
go test ./...
go test -race ./...
go vet ./...
go build ./cmd/openai
```

The default suite is hermetic: API calls use synthetic transports and Codex process tests execute the test binary as a fake helper. No API key, installed Codex, microphone, or paid model access is needed. CI runs those checks on Linux, macOS, and Windows.

Historical live integration examples are separately gated. Running them requires both the `integration` build tag and `OPENAI_LIVE_TESTS=1`, plus deliberately configured credentials and installed Git and Codex executables. They can incur charges and let Codex change a temporary local test repository. They are not part of CI. Never enable them merely to run the normal test suite.

## Decisions (public beta)

The native Decisions endpoint evaluates typed predicates, choices, and ordered scores. This first interface accepts text, including stdin; it does not translate Decisions into Chat/Responses requests on other providers.

```sh
openai decisions predicate 'This item is damaged' --question 'Is damage reported?'
openai decisions choice 'I need a refund' --question 'Which team should help?' \
  --choice 'billing=Payments and refunds' --choice 'support=Product usage'
openai decisions score 'The service is unavailable' --question 'How severe is the issue?' \
  --level 'low=Minor inconvenience' --level 'high=Work is blocked' --output json
```

The default is `gpt-6-luna`, the model currently documented for the public beta. Predicate values are probabilities, choice values select one supplied option, and scores are probability-weighted averages of zero-based level indices. JSON output retains the complete probability distributions and unknown response fields. Confidence is a model estimate, not a guarantee; validate thresholds against your own labeled data. Availability and beta behavior can change; see the [official Decisions guide](https://developers.openai.com/api/docs/guides/decisions).

### Ask multiple questions in one request

Pipe one text input to `decisions batch`. The [question file](examples/decisions/questions.json) specifies a model and a mix of predicate, choice and score questions. An explicit `--model` overrides the file.

```sh
openai decisions validate examples/decisions/questions.json
printf '%s' 'I was charged twice' |
  openai decisions batch --questions examples/decisions/questions.json -o json
```

`decisions validate` checks the question format locally, without contacting a model. Omit the file to read stdin. Use `-o json` for a count on success. Invalid input exits nonzero. To generate questions in a pipeline, use `openai decisions batch --questions - 'example input'`. For sensitive input, keep the questions in a file and pipe the input as shown above.

Match answers by name and handle refusals. In Go, use [decisions.DecodeBatch](decisions/batch.go) and pass `batch.Request(text)` to [decisions.Create](decisions/decisions.go) with your configured SDK client.

## File audio

```sh
openai audio transcribe recording.wav
openai audio transcribe recording.wav --output json
openai audio speech 'Hello from the CLI' --file speech.mp3
printf 'Read this aloud' | openai audio speech --voice cedar --format wav --file speech.wav
openai audio speech 'Hello' --format pcm --file - > speech.pcm
```

Transcription defaults to `gpt-transcribe`; speech defaults to `gpt-4o-mini-tts` with the `marin` voice. Both can be selected with the subcommand's `--model`. Transcription accepts a regular file up to 25 MB. Speech accepts at most 4096 characters and supports MP3, Opus, AAC, FLAC, WAV, and PCM. Raw PCM is not a WAV container.

Speech output never overwrites an existing file. A complete owner-readable temporary file is published without replacing another writer's destination; request or write errors remove the temporary data. Binary stdout must be redirected away from a terminal. These commands do not record from a microphone or play audio automatically. Make clear to listeners that generated speech is AI-generated. See [file transcription](https://developers.openai.com/api/docs/guides/speech-to-text) and [text to speech](https://developers.openai.com/api/docs/guides/text-to-speech) for model-specific capabilities.

The tests use in-memory mock HTTP transports and a generated silent WAV fixture. No recording, playback, real API call, or paid-service validation is part of the default tests. GPT-Live is a separate session protocol and is not emulated by combining these file-audio commands.

## Bounded GPT-Live file transport

`openai live` is an explicit, headless file-audio client for the GPT-Live primary WebSocket protocol. It does not open a microphone, play speakers, or use the different Realtime API event protocol.

Live accepts the shared API key, organization, project, and base URL configuration, plus `--output`/`-o` for its final report. Its local `--model` selects the Live voice model rather than the text model. Use `--duration` to limit the session; the HTTP-only `--timeout` flag does not apply. Explicitly supplying `--timeout`, `--legacy`, `--temporary`/`-t`, `--history-dir`, or `--session` is an error, even with an empty, false, or default value. Live does not use local chat history. Keep `--stream` and `--web-search` disabled.

```sh
openai live --input-pcm input.pcm --output-pcm reply.pcm \
  --sample-rate 24000 --duration 30s --listen-after 5s --output json
```

To keep Live instructions out of shell history and process arguments, use `--instructions-stdin < instructions.txt` (up to 16 KiB of UTF-8). This also works with `--check`. Omit `--controls` because it reads the same input stream.

Before starting a session, add `--check` to inspect the same explicit paths and configuration offline:

```sh
openai live --check --input-pcm input.pcm --output-pcm reply.pcm \
  --sample-rate 24000 --duration 30s --listen-after 5s --output json
```

This requires no credentials and makes no network connection. It reads only the selected regular input file's metadata and at most 12 header bytes, rejects the same invalid configuration and obvious WAV/size/sample-boundary errors as a normal run, and checks that output/log paths are new with existing parent directories. It creates no files and does not read `--controls` input. Both PCM paths remain required; omit `--check` to start the session. Text and JSON reports describe the selected settings and explicitly leave credentials, service/model/voice availability, output write permissions, and hardware unverified. Raw PCM's actual encoding, channels, sample rate, and audio quality cannot be inferred from these checks; the format is an assumption, and `--sample-rate` does not resample the input. Successful checks do not guarantee that a later session or file write will succeed.

Input/output are raw mono signed 16-bit little-endian PCM at 16 or 24 kHz, not WAV containers. Convert/resample input beforehand; changing `--sample-rate` does not resample bytes. Input is paced in 20 ms frames. After EOF, the client sends silence for `--listen-after`, then requests a close. The explicit duration limit can cut off a reply; GPT-Live has no output-audio-done event to infer when it is safe to stop listening.

Defaults: `gpt-live-1`, voice `marin`, a `gpt-6-luna` Responses backend with a 1024 output-token cap, a 1-minute session duration (maximum 10 minutes), and 5 seconds after EOF. No backend tools or server recording storage are configured. Voice is billed by duration, with backend model usage charged separately. The transport has 15-second startup/finalization bounds, no automatic reconnect/retry, capped frames/usage metadata, and same-origin-only authentication: redirects are rejected, and non-TLS connections are limited to loopback.

Add `--controls` to read line commands from stdin:

- `mute`: stop forwarding file samples locally and request server mute
- `unmute`: resume only after the matching server acknowledgment
- `close`: stop input and finalize the session, then save successful output

Muting input does not stop backend work or assistant speech. Ctrl+C requests graceful finalization but returns cancellation and does not publish the output file. Other errors also discard temporary audio. A successful explicit/EOF/duration close publishes a complete new file without replacing existing data. Microphone capture, playback interruption, and hardware/device integration are later work, not implied by these controls.

Control/transcript/backend events are logged only when `--event-log events.jsonl` selects a new private regular file; audio remains in its selected PCM file. A slow event consumer triggers bounded shutdown rather than blocking the session. An unread stderr pipe cannot block the Live protocol loop. JSON stdout reports whether final usage was confirmed and whether audio was saved. `session.usage.updated` is cumulative, and `session.closed` supplies the final voice duration; backend token usage is kept separately. A socket failure or timeout before `session.closed` is reported as unconfirmed finalization, not successful completion.

Tests cover synthetic PCM, protocol ordering, acknowledged mute/unmute, cancellation/backpressure, final-usage collection, truncation/timeouts, and loopback WebSocket/auth/redirect contracts. Real GPT-Live service behavior, audio quality, microphone access, and playback are untested. See [GPT-Live WebSockets](https://developers.openai.com/api/docs/guides/voice-websockets?api=live) and [session lifecycle](https://developers.openai.com/api/docs/guides/live-conversations).

### Interactive Codex workspace

Run `openai codex tui --cd ./project` in a terminal to open a fresh thread using
the separately installed Codex app-server. Enter sends a prompt, Alt+Enter or
Ctrl+J inserts a newline, F6 switches composer/workspace focus, Ctrl+C requests
interruption of a known active turn, and Ctrl+Q closes the local session.

The current-turn timeline shows streamed messages, command output, file patches,
plans, and diffs. Installed Codex configuration and persistence remain in effect;
turns may incur charges. Approval/input requests are rejected with a visible
notice, so use the native Codex client for those workflows. No existing history
is read. `--no-color` (or nonempty `NO_COLOR`) and `--reduced-motion` are available.

See [the runtime contract](internal/codexsession/README.md) and
[workspace controls](docs/codex-tui-runtime.md) for boundaries and synthetic-only
verification. The existing `openai codex exec` command is unchanged.

## Read-only computer use in Go

The [computer example](computer/observe_test.go) connects a Responses computer call to an in-memory display. Run it offline with `go test ./computer -run ExampleObservation -v`.

Give `computer.NewObservation` a trusted approval callback and an isolated, redacted display source. One approval attempt consumes the grant. The adapter rejects pending safety checks, input actions and multi-action batches. It returns a screenshot input item for your application to review before sending. Keep the image out of logs. The callbacks run inside your process with its privileges. No desktop, plugin or worker gets connected automatically.

### Prepare a screenshot from the CLI

Review a redacted PNG from an isolated display and record its SHA-256 digest. Supply that digest independently of the agent request. On Linux use `sha256sum redacted.png`, on macOS `shasum -a 256 redacted.png`, or on Windows `(Get-FileHash redacted.png).Hash.ToLowerInvariant()`.

```sh
openai computer observe --frame redacted.png --sha256 "$REVIEWED_SHA256" \
  < call.json > private-output.json
```

The command accepts one completed `computer_call` requesting a screenshot with an explicitly empty safety checklist. It refuses clicks, batches of multiple actions, changed frames and output to a terminal. It never captures the desktop or uploads the result. Protect the output file containing the image. PNGs are limited to 8 MiB, 4096 pixels per side and 8,847,360 pixels total. The JSON result is limited to 16 MiB.

In Go, call `observation.ObserveJSON(ctx, raw)` to process a Responses item with the same one-shot grant as `Observe`.
