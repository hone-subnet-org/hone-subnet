# Local evaluation diagnostics

Validators write one round outcome and one evaluation record for each assigned
miner to `v3_evaluations.jsonl`, beside the configured score-state file. Each
line is a JSON object. These records are local to the
validator; they are never sent anywhere. Separately, and on by default, a
validator sends each graded miner a short notice about its own result, straight
to that miner. See "Failure notices sent to miners" below.

```bash
tail -f data/v3_evaluations.jsonl
```

Set `VALIDATOR_DIAGNOSTICS_FILE` to choose another path, or set it to an empty
string to disable recording. The default retains the active file and three
backups, each up to 8 MiB. Retention is by bytes, not by time or round count.
New files use mode `0600`. A storage or logging failure produces a warning
and does not change scores or interrupt the validator.

Every record identifies the validator hotkey, challenge ID, and task ID.
Miner records also identify the miner hotkey and the UID assigned for that
challenge. Ownership is identified by hotkey; UIDs may later be reassigned.
The stable `record_id` is independent of the timestamp. A consumer combining
records or replayed logs should deduplicate by that ID and retain the latest
record. There is no persistent local deduplication index.
Writes are best effort: a storage failure can leave only some records for a
round. A missing miner record is not evidence of success, failure, or score credit.

The log uses `schema_version: 1`. Consumers should tolerate additional reason
codes and fields and skip record types they do not recognize. Each serialized
line is at most 4 KiB; to meet that cap the optional `failed_check` is dropped
first, then the optional `dispatch_detail`, then the optional reason. An
interrupted write can leave a malformed line anywhere in
the file, since the next write ends it and carries on; readers should skip any
line that does not parse. Run only one validator writer for each log path.

## Reading an outcome

- `round_status`: `completed`, or `abandoned` when the round did not produce
  scoreable results. A failed lease has no assigned task and creates no records.
- `status`: the miner's evaluation was `passed`, `failed`, `rejected`, or
  `abandoned`; `not_evaluated` means it did not reach evaluation.
- `reason_code` and `stage`: identify the result and where it occurred. The
  bounded `reason` adds an explanation, such as a static patch rejection.
- `dispatch_reason_code`: records a local dispatch problem independently of
  the server's artifact verdict. For example, `not_serving` can accompany
  a server verdict of `artifact_invalid`.
- `dispatch_detail`: with a dispatch code, the exact local cause in one
  bounded sentence, as the validator saw it at the time. For
  `response_unavailable` it names the check the response failed: `signed by a
  different hotkey`, `signature timestamp outside the +/-8 s window: off by
  +9.4 s`, `signature does not verify`, `response is not UTF-8`, `response
  does not parse: submission.sha256: ...` (the first validation error; a
  wrong role or format fails here, since the response type pins both),
  `submission does not match its slot: upload ID` or `... 70000 bytes, limit
  65536`, `miner response exceeds byte limit`, `HTTP 503: ...` (the status
  and up to 512 bytes of the body), the transport exception class alone such
  as `ConnectError`, `ConnectTimeout`, `PoolTimeout`, `RemoteProtocolError` or
  `ReadError` (its message could describe the validator's own network), `no
  response within 1170 s`, the time actually waited, for a miner that was
  reached but gave no complete response before the validator gave up,
  `validator could not send: lease too short to dispatch` or
  `validator could not send: request body did not reach transport before
  signature deadline` for a request that never left, or `validator error:
  <class>` when the validator itself
  failed before or inside the exchange, with the message printed to the
  validator's journal only. For `dispatch_failed` it is the exception class
  and message, cut to 512 bytes; the submission committed to the problem
  server carries the class alone. `null` without a dispatch code.
- `checks_passed`, `checks_executed`, `checks_total`, `checks_skipped`: count
  passed outcomes, passed or failed outcomes, all manifest checks, and remaining
  checks. Totals are `null` until the verifier manifest is loaded. These count
  recorded outcomes, not container launches: an infrastructure interruption
  before an outcome is recorded can leave that check marked skipped.
  Early stopping is unchanged.
- `grading_duration_ms` and `response_latency_ms`: describe grading and response
  time when available. A failed dispatch is timed too: `response_latency_ms`
  is the time from the validator starting this miner's request until the
  failure, so a fast rejection can be told from a timeout. It is `null` for
  `not_serving`, where the validator never tried,
  and `grading_duration_ms` is `null` for miners without an evaluation record.
- `reason`: for a `timeout` verdict it names what timed out, its limit and how
  long it ran, for example `check c03 timed out: limit 30 s, elapsed 31.2 s`,
  `setup timed out: ...` or `script timed out: ...`.
- `failed_check`: the six-line description of the failing check that was
  available for this evaluation, when one could be rendered; otherwise `null`. It
  states what the check required, never what the miner printed. It is not proof
  the miner received it: details may be switched off, delivery is best effort,
  and a partial evaluation from an abandoned round is recorded here too.
- `score_effect`: `unchanged` for an abandoned round, or `not_reported` for a
  completed round. These are evaluation records, not proof of a credited reward
  or persisted observation for an individual miner. Registration eligibility
  and scoring remain separate decisions.

A miner can have `status: passed` with `round_status: abandoned`: its checks
passed, but a later infrastructure failure prevented the whole round from
updating scores. Partial outcomes are retained only for diagnostics. Records
are written after the callback has attempted normal score persistence.

## Miner and submission reason codes

| Code | Meaning |
| --- | --- |
| `not_serving` | No matching serving miner client was available. |
| `dispatch_failed` | The solver raised during dispatch. |
| `response_unavailable` | No validated signed response was returned. This can include transport, signature, or response-format failure; it does not prove miner fault. |
| `slot_mismatch` | The server reported an upload-slot mismatch. |
| `artifact_invalid` | The server reported an invalid submission artifact. |
| `trajectory_invalid` | The server reported an invalid trajectory. |
| `patch_static_rejected` | Public static patch validation rejected the bytes, format, or mode. |
| `patch_apply_failed` | Git rejected the patch or could not apply it after its check. |
| `patch_rejected` | A patch rejection without a more specific local code. |
| `script_rejected` | Public script validation rejected its bytes or size. |
| `working_directory_invalid` | Candidate changes removed or invalidated a required directory. |
| `setup_failed` | Setup exited unsuccessfully. |
| `check_failed` | A check's output or exit status did not match its expectation. |
| `timeout` | Candidate execution or an inspection reached its time limit. |
| `memory_limit` | A container was killed for exceeding its memory limit. |
| `output_limit` | A container exceeded a stdout or stderr limit. |
| `result_tree_invalid` | The result contains an unsafe path/entry or exceeds tree limits. |

Dispatch codes describe local observations, not a new fault-attribution policy.
For example, a local signing or transport-start failure can currently result
in no signed response. The diagnostic code does not change how that outcome
is handled by the existing round and server logic.

Once dispatch has run, the validator also prints one journal line per round
summing it up by cause, for example
`[validator] dispatch: 110 ok, 12 rejected (8 signature timestamp outside the +/-8 s window, 3 response does not parse, 1 no response within 1170 s), 2 not serving`.
`ok` counts signed, slot-matched responses. Rejections are grouped by the
text before the colon of their detail.

## Round and infrastructure reason codes

| Code | Meaning |
| --- | --- |
| `lease_unavailable` | No usable challenge was leased; there is no per-miner log record. |
| `unsupported_profile`, `unsupported_verifier_policy`, `unsupported_task` | The leased contract is unsupported. |
| `insufficient_storage` | A free-space check failed. |
| `slot_pool_mismatch` | The lease pool was not exactly the first miners the validator offered. |
| `lease_quorum_mismatch` | The lease's signed-response quorum differs from release policy. |
| `lease_too_short` | The lease left miners less time than release policy requires. |
| `quorum_not_met` | Too few signed responses were available to commit. |
| `commit_failed`, `reveal_mismatch` | Commit/reveal failed or did not match the lease. |
| `grading_expired` | The grading window expired. |
| `submission_format_mismatch`, `submission_grant_mismatch` | A grant disagreed with the task or signed response. |
| `submission_download_failed` | A committed submission could not be retrieved or verified. |
| `workspace_invalid` | A required baseline workspace directory was unavailable. |
| `workspace_download_failed`, `workspace_extraction_failed`, `workspace_materialization_failed` | Workspace preparation failed at the named stage. |
| `patch_tool_failed`, `setup_unavailable`, `script_unavailable`, `verifier_unavailable` | The validator could not run the required tool or container. |
| `verifier_download_failed`, `verifier_invalid` | The verifier could not be retrieved, extracted, or loaded. |
| `cleanup_failed` | Managed workspace cleanup failed. |
| `validator_error` | Another validator failure occurred; `stage` identifies the operation. |

The feedback a validator sends the problem server is unchanged: it still carries
only uid, hotkey, pass or fail and a grading duration, byte for byte as before,
and the old VALIDATOR_FAILURE_EXPLANATIONS setting no longer exists.

Round outcome and miner evaluation records do not include signed URLs, response
headers, miner response bodies, the miner's own check output, or verifier code.
A miner evaluation's `failed_check` does state the expected output for the
failing check, exactly as the miner is sent it. The log does not record what the
miner's program printed or where its output first differed; an operator who
needs that has to reproduce the check. Nothing in this log is sent to the
problem server or to a miner.

## Failure notices sent to miners

When a graded round finishes, the validator sends one small signed message to each
miner it graded, straight to that miner's axon: `passed`, or the reason the
submission failed or was rejected. There is no problem server involved and nothing
is stored centrally. Two settings control it, both on by default:

- `VALIDATOR_FAILURE_NOTICES` sends the notices at all.
- `VALIDATOR_FAILED_CHECK_DETAILS` adds the failing check's command and expected
  output. With it off, a miner gets the reason code and, for a rejected response, the
  short local cause described below, but never a check display.

A notice is `POST {miner axon}/v3/failure`, signed the same way a task is, and
carries the protocol version, the fixed message type `failure_notice_v1`, the
challenge and task ids, the recipient's own uid and hotkey, and a `failure` object
holding `version`, `reason_code` and an optional `failed_check` display. For an
inline check the display carries the check's script itself, so the miner sees the
test it failed.

When the validator got no usable response from the miner, the `failure` object
also carries `dispatch_reason_code`, and for `response_unavailable` a
`dispatch_detail`: the same sentence the validator recorded for itself, at
most 200 printable characters, describing only that miner's own response. For
an HTTP error the miner gets the status alone, `HTTP 503`, since the body is
unsigned text from whatever answered. So
a miner can tell "your response was rejected because its signature timestamp
was 9 s off" from a bad upload. A `dispatch_failed` code goes out alone: the
exception behind it is the validator's own and stays in its local record.
Both keys are absent, not null, when there is nothing to say. A miner on the
previous release refuses unknown keys; it is then sent the reason alone,
once, like a display it refuses.

The reason codes are the miner and submission codes tabled above, plus `passed`
for a submission that passed every check. A round or infrastructure cause, or a
missing code, is reported as the generic `evaluation_failed`. The `failed_check` display is only ever attached to
`check_failed` at the check stage, and it is the same six-line text described
below. It never contains the miner's own output, the check id, its position, or
the number of checks.

Delivery is deliberately cheap and forgettable. One attempt per miner, no retries
and no redirects, at most 32 in flight, 2 seconds for one exchange and 15 seconds for
the whole batch, at most 1024 recipients. The one exception: a miner that refuses
a notice with a display as too large (400 or 413), as a miner on an older release
does, is sent the reason alone, once. An old miner without the route, an
offline miner, or a slow one simply gets nothing. Nothing here can change a grade, a
score or a weight, and the round is already finished when it runs. A notice is sent
only for a completed round, only to a registration the round actually assigned and
graded, and only when the score file was written successfully: an operator who
disables score persistence receives no notices either. The cost is bounded but not
zero, so a round can take up to fifteen seconds longer when many miners are
unreachable.

### What a miner does with one

The reference miner adds the route and prints what it receives, for example:

```
[demo-miner] feedback: check_failed challenge chal-8f21 task 9c4f000000000000
[demo-miner] feedback:   Command (argv): ["/usr/bin/python3","main.py"]
[demo-miner] feedback:   Working directory: "/work"
[demo-miner] feedback:   Stdin: ""
[demo-miner] feedback:   Required exit code: 0
[demo-miner] feedback:   Required stdout: "red-fox\n"
[demo-miner] feedback:   Required stderr: not checked
```

A rejected response adds one line saying what the validator saw:

```
[demo-miner] feedback: artifact_invalid challenge chal-8f21 task 9c4f000000000000
[demo-miner] feedback:   validator saw: response_unavailable, signature timestamp outside the \xb18 s window: off by +9.4 s
```

A pass is the header alone:

```
[demo-miner] feedback: passed challenge chal-8f21 task 9c4f000000000000
```

Nothing is written to disk. Operators who want history should capture the miner's
stdout, which most process managers do; retention is then whatever that environment
keeps.

A miner implementing its own receiver should do what the reference does. Refuse
anything it cannot verify: without a wallet identity or a metagraph view it answers
403 rather than trusting the sender. Check the signature, that the message was
signed for this miner, and that the signer is a validator under the same policy the
miner already applies to tasks, which honours its own stake and permit settings.
Refuse a replayed request. Refuse a notice addressed to another miner. Then check
that the notice matches a task this miner actually answered for that validator, with
the same uid and hotkey: a valid signature proves who sent it, not that they graded
you. That memory holds 256 tasks for two hours and is lost on restart, so a notice
about an older task is refused. A repeat for the same task is accepted and ignored.
The reply is a fixed `{"accepted": true}`, which is an acknowledgement and no more.

Treat the text as untrusted. The reference miner escapes everything that is not
printable ASCII rather than deleting it, prints the reason before any identifier so
a long id cannot hide it, never truncates the display, and drops it entirely with a
short note if it is too large to print. Output runs off the event loop, at most four
at once, and excess is refused immediately rather than queued, so notices cannot
interfere with solving.

### What the display can cover

The display describes the FIRST check that failed, in the order the manifest
already runs them. It is not the shortest or a minimized case, and finding it
costs no extra grading runs. Later checks never ran and are never named.

Two shapes of invocation check are rendered:

- an allowlisted Python executable, `/usr/bin/python3` or
  `/usr/local/bin/python3`, followed by one `.py` script path that resolves inside
  `/work`; the script is part of the miner's own workspace;
- the same executable followed by `-c` and an inline script: the display then ends
  with `Inline script:` and the script verbatim, which is the test itself.

In both, no other interpreter flags, arguments or shell; the stdin and expected
streams must decode as UTF-8; and the whole display must fit 256 KiB measured as
an escaped JSON string.

Anything else gets the reason code and no display: inspection checks that run the
verifier's own checker, suites, other interpreters, compiled languages, build
steps, and any check whose data is too large or not UTF-8. Compiler and build
output are never forwarded, and an existing setup or execution failure is never
relabelled as a compilation failure.

A notice is at most 320 KiB on the wire, and a miner should refuse anything
larger.

The display states what the check required. It is not a reproduction recipe:
setup and any earlier checks run first in the same workspace, so running the
shown command alone can behave differently.

### Before enabling the display

`VALIDATOR_FAILED_CHECK_DETAILS` shows the expected answer for the failing case.
That is safe only while a task is never dispatched more than once, which is a
guarantee from task generation and not something this repository enforces. Turn the
setting off BEFORE any change that allows a task to be reused. Turning it off later
cannot unsay what was already shown. Reason-only notices carry no such assumption.

## Trajectory spot checks

Every submission comes with a trajectory: the model turns and the tool calls it
made, with the model's reasoning and per-token log-probabilities when the
provider returns them. After a graded round, a
validator sends a sample of these to an evaluation service for review. Fabricated
or inconsistent traces may be penalized through a separate mechanism; this
sender only reports references, and applies no penalty itself.

The validator never holds the trajectory itself. It sends a small signed ticket
naming the uploaded file, its hash and size, along with the challenge, task and
miner registration, and the service fetches the file from storage. Every
submission the server accepted at commit is eligible, whether it then passed,
failed, or was rejected during grading; a submission rejected at commit has no
trusted trajectory and is not. The draw is made per submission with local
randomness.

Three settings control it. It is off until the first two are set:

- `VALIDATOR_TRACE_CHECK_URL`, the service address, HTTPS only.
- `VALIDATOR_TRACE_CHECK_HOTKEY`, the identity the ticket is signed for. The
  service should verify the validator's signature against the metagraph exactly
  as a miner does.
- `VALIDATOR_TRACE_CHECK_RATE`, the expected fraction of eligible submissions
  sampled, default 0.01. It is a selection rate, not delivered coverage: a
  service outage or deadline lowers what arrives.

Delivery is best effort and bounded: one request per sampled submission, no
retries, at most four in flight, two seconds per request and five for the batch,
and the reply is not read beyond its status. Nothing about it can change a grade,
a score or a weight, and the validator reads no result back. The evaluation
service is not part of this repository; it must fetch by upload id, hold uploads
long enough to fetch them after the round, bind the stored file to the challenge,
task, miner and trajectory role, and match the size and hash of what it fetched.

## Scoring interpretation

An eligible passing miner contributes 1. Response latency is measured and
reported in diagnostics but does not change the contribution: the release
speed floor is 1, which switches the speed factor off. Failed or rejected
evaluations contribute zero. Abandoned rounds add no observations, and neither
does a completed round that no miner passed.

Weights follow rank, not the size of the score gap. Miners with a score above
zero are ranked best first, ties going to the lower UID. The best gets weight
1 and each next miner 0.995 times the weight of the one above it, normalized
to sum to 1. A miner's
score is its mean contribution over the window, except that a new miner's
score ramps linearly to full over its first 30 observations: after 15 it is
half what the same results would score once mature, which usually ranks it
lower.

The local score window retains up to 100 recorded observations. The pooled
window adds other validators' signed rounds from the shared ledger, at most 50
per validator per miner inside four days, each round counting equally; pooled
observations count toward the 30-observation ramp, and the ranking is taken
over the pooled scores. The local window is not necessarily 100 wall-clock rounds:
serving miners not sampled for a task do not receive an observation, while
previously observed nonserving miners receive zero on completed rounds when
nonresponder decay is enabled. A hotkey change resets the old registration's
history. The release policy controls these values, independently of diagnostics.
