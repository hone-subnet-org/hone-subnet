"""V3 decentralized validator runtime."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np

from ..config import Settings, get_settings
from ..policy import (
    LEGACY_SCORE_WINDOW_SECONDS,
    RELEASE_POLICY,
    ValidatorPolicy,
)
from ..problemserver.client import (
    next_lease_not_before,
    require_secure_problem_url,
)
from ..scoring.eval_engine import EvalEngine, rank_weights, zero_blocked
from ..v3.client import V3ProblemServerClient
from ..v3.diagnostics import EvaluationLog
from ..v3.ledger import RoundLedger
from ..v3.pool import Disagreement, LedgerPool, validating_with_stake
from ..v3.reasons import RoundReason
from ..v3.release import default_grading_concurrency
from ..v3.release import round_policy as v3_round_policy
from ..v3.round import apply_round_scores, dispatch_summary, evaluate_round
from ..v3.selection import eligible_miners, next_offer
from .feedback_sender import send_failure_notices
from .live import SendGate, _solver_clients
from .trace_check import send_trace_checks
from .validator import ValidatorNeuron

_WEIGHTS_RATE_LIMIT_MARGIN = 20
_MAX_WEIGHT_DETAIL_CHARS = 200
_MAX_WEIGHT_FIELD_CHARS = 80


def _weight_result_status(result: object) -> tuple[bool, str]:
    """Normalize legacy tuple/bool and modern Bittensor extrinsic results."""
    success = getattr(result, "success", None)
    if success is not None:
        return bool(success), str(getattr(result, "message", "") or "")
    if isinstance(result, tuple):
        ok = bool(result[0]) if result else False
        message = str(result[1]) if len(result) > 1 else ""
        return ok, message
    return bool(result), ""


def _weight_failure_detail(result: object) -> str:
    """Return bounded single-line SDK ``error``/``data`` without raising."""

    def render_field(name: str) -> str:
        try:
            value = getattr(result, name)
        except Exception:  # noqa: BLE001 - diagnostics must never break weights
            return ""
        try:
            if value is None or value is False:
                return ""
            if isinstance(value, str):
                rendered = value
            else:
                if hasattr(value, "__len__") and len(value) == 0:
                    return ""
                if isinstance(value, (int, float)) and value == 0:
                    return ""
                rendered = repr(value)
        except Exception:  # noqa: BLE001 - hostile SDK values are non-fatal
            return ""
        rendered = " ".join(rendered.split())
        rendered = "".join(ch for ch in rendered if ch.isprintable())
        if not rendered:
            return ""
        if len(rendered) > _MAX_WEIGHT_FIELD_CHARS:
            rendered = rendered[: _MAX_WEIGHT_FIELD_CHARS - 3] + "..."
        return f"{name}={rendered}"

    parts = [part for name in ("error", "data") if (part := render_field(name))]
    return " ".join(parts)[:_MAX_WEIGHT_DETAIL_CHARS]


def _weights_rate_limited(
    blocks_elapsed: Optional[int], chain_limit: Optional[int]
) -> bool:
    """Mirror the chain's strict admission boundary for diagnostics."""
    return bool(
        blocks_elapsed is not None
        and blocks_elapsed >= 0
        and chain_limit is not None
        and chain_limit > 0
        and blocks_elapsed < chain_limit
    )


def _weight_failure_report(result: object, validator: ValidatorNeuron) -> str:
    """Explain a failed, otherwise silent weight submission without raising."""
    try:
        ok, message = _weight_result_status(result)
    except Exception:  # noqa: BLE001 - diagnostics must not mask submission
        ok, message = False, ""
    if ok or message:
        return ""

    detail = _weight_failure_detail(result)
    if detail:
        return detail

    try:
        current = int(validator.subtensor.get_current_block())
    except Exception:  # noqa: BLE001 - retain the context that is available
        current = None
    try:
        uid = validator.uid
        if isinstance(uid, bool) or not isinstance(uid, int) or uid < 0:
            raise ValueError("invalid validator uid")
        last_update = int(validator.metagraph.last_update[uid])
    except Exception:  # noqa: BLE001 - optional diagnostic context
        last_update = None
    elapsed = (
        current - int(last_update)
        if current is not None and last_update is not None
        else None
    )
    chain_limit = getattr(validator, "chain_weights_rate_limit", None)
    effective = getattr(validator, "weights_interval_blocks", None)
    report = (
        f"current_block={current if current is not None else 'unknown'} "
        f"last_update_block={last_update if last_update is not None else 'unknown'} "
        f"blocks_elapsed={elapsed if elapsed is not None else 'unknown'} "
        f"chain_limit={chain_limit if chain_limit is not None else 'unknown'} "
        f"effective_interval={effective if effective is not None else 'unknown'}"
    )
    if elapsed is not None and chain_limit is not None:
        report += f" rate_limited={_weights_rate_limited(elapsed, chain_limit)}"
    return report


def _read_weights_rate_limit(
    validator: ValidatorNeuron, netuid: int
) -> Optional[int]:
    """Read a trustworthy positive chain limit, or fall back with a warning."""
    try:
        reader = getattr(validator.subtensor, "weights_rate_limit")
        value = reader(netuid)
    except Exception as error:  # noqa: BLE001 - startup must retain safe fallback
        print(
            "[validator] WARN: could not read chain weights rate limit; "
            f"using configured interval ({error})"
        )
        return None
    if type(value) is not int or value <= 0:
        print(
            "[validator] WARN: chain returned an invalid weights rate limit; "
            "using configured interval"
        )
        return None
    return value


def effective_weights_interval(
    configured: int, chain_limit: Optional[int]
) -> int:
    """Apply the chain-derived rate-limit floor plus its fixed safety margin."""
    configured_interval = int(configured)
    if type(chain_limit) is not int or chain_limit <= 0:
        return configured_interval
    return max(
        configured_interval,
        chain_limit + _WEIGHTS_RATE_LIMIT_MARGIN,
    )


def _apply_weights_rate_limit(
    validator: ValidatorNeuron,
    settings: Settings,
    policy: ValidatorPolicy = RELEASE_POLICY,
) -> None:
    """Install the startup chain-derived cadence and retain its source value."""
    chain_limit = _read_weights_rate_limit(validator, settings.netuid)
    validator.chain_weights_rate_limit = chain_limit
    validator.weights_interval_blocks = effective_weights_interval(
        policy.weights_interval_blocks,
        chain_limit,
    )


def _validator_http_limits(settings: Settings) -> httpx.Limits:
    """Size the connection pool for a true single-wave full-pool dispatch."""
    dispatch = max(1, int(settings.validator_dispatch_concurrency))
    return httpx.Limits(
        # Reserve a few slots for the problem server and metagraph turnover
        # while every configured miner-dispatch permit is in use.
        max_connections=dispatch + 8,
        max_keepalive_connections=min(dispatch, 64),
    )


# TCP keepalive on every validator connection. A /solve request is silent
# while the miner works, up to the whole solve window, and some networks drop
# a TCP connection after ~10 idle minutes; that validator then loses every
# answer slower than that. A probe and its ACK every minute help keep stateful
# NATs and firewalls from expiring the connection. Application-level timeouts
# on the path (an L7 proxy in front of a miner) are untouched. The probe count
# is sized so unanswered probes cannot run out before the solve deadline:
# 60 s + 60 probes x 60 s = 3660 s, more than SOLVE_DEADLINE_CEILING_S plus
# the dispatch grace. A busy miner's kernel answers probes, so only a dead
# path ever fails this way, and a path that answers probes with a reset
# fails at once; that is the keepalive trade-off.
KEEPALIVE_IDLE_S = 60
KEEPALIVE_INTERVAL_S = 60
KEEPALIVE_PROBES = 60


def _keepalive_socket_options() -> list[tuple[int, int, int]]:
    """Socket options that turn on TCP keepalive with the tuning above (Linux names)."""
    return [
        (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
        (socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, KEEPALIVE_IDLE_S),
        (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, KEEPALIVE_INTERVAL_S),
        (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, KEEPALIVE_PROBES),
    ]


def _validator_http_transport(settings: Settings) -> httpx.AsyncHTTPTransport:
    """The validator's connection pool: sized for a full-pool wave, kept alive while miners think.

    An explicit transport is the only place httpx takes socket options. With
    one, httpx no longer reads HTTP_PROXY, HTTPS_PROXY or ALL_PROXY from the environment,
    so the validator always connects directly. Client-level limits would be
    ignored too; they belong here.
    """
    return httpx.AsyncHTTPTransport(
        limits=_validator_http_limits(settings),
        socket_options=_keepalive_socket_options(),
    )


def _grading_concurrency(settings: Settings, policy: ValidatorPolicy, state_dir: Path) -> int:
    """The operator's setting, or a size that fits this host."""
    if settings.validator_grading_concurrency is not None:
        return settings.validator_grading_concurrency
    cpus = os.cpu_count() or 1
    memory_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    probe = state_dir  # the state directory may not exist yet: measure its filesystem
    while not probe.exists():
        probe = probe.parent
    free_disk_bytes = shutil.disk_usage(probe).free
    sized = default_grading_concurrency(
        policy, cpus=cpus, memory_bytes=memory_bytes, free_disk_bytes=free_disk_bytes
    )
    print(
        f"[validator] grading concurrency {sized} for this host "
        f"(cpus={cpus} memory={memory_bytes / 1024**3:.0f}GiB free_disk={free_disk_bytes / 1000**3:.0f}GB); "
        "set VALIDATOR_GRADING_CONCURRENCY to override"
    )
    return sized


POOL_SYNC_BUDGET_S = 20.0  # the most of a round the ledger pull may take
POOL_PAGES_PER_SYNC = 5  # pages pulled per completed round; the rest waits for the next


def _ledger_admission(metagraph: Any, policy: ValidatorPolicy):
    """Who counts right now: validating with enough stake, looked up once per hotkey."""
    cache: dict[str, bool] = {}

    def admit(hotkey: str) -> bool:
        if hotkey not in cache:
            cache[hotkey] = validating_with_stake(metagraph, hotkey, min_share=policy.v3_pool_min_stake_share)
        return cache[hotkey]

    return admit


async def _sync_pool(
    pool: LedgerPool,
    client: V3ProblemServerClient,
    metagraph: Any,
    policy: ValidatorPolicy,
    path: Path,
    *,
    now: float | None = None,
) -> None:
    """Pull what the ledger has since our cursor, a bounded number of pages,
    admit by signature, permit, trust and stake, and keep the state on disk.
    A 404 means the server does not serve the ledger yet: nothing changes.
    After a pull, validators whose verdicts on a miner are far from the other
    pooled validators' are named in the log."""
    current = time.time() if now is None else now
    admit = _ledger_admission(metagraph, policy)
    taken = dropped = pages = 0
    started = time.monotonic()
    for _ in range(POOL_PAGES_PER_SYNC):
        remaining = POOL_SYNC_BUDGET_S - (time.monotonic() - started)
        if remaining <= 0:
            break  # the rest waits for the next round; the cursor is where we stopped
        before = pool.cursor
        try:
            # The whole fetch, retries and body included, must fit what is left
            # of the budget: a server trickling bytes cannot hold the round loop.
            fetched = await asyncio.wait_for(client.fetch_rounds(since=before), timeout=remaining)
        except asyncio.TimeoutError:
            print(f"[validator] ledger: fetch exceeded the {POOL_SYNC_BUDGET_S:g} s budget; keeping the pool as it is")
            break
        if fetched.status == 404:
            break  # the server does not serve the ledger yet
        if fetched.page is None:
            print(f"[validator] ledger: fetch failed (HTTP {fetched.status}); keeping the pool as it is")
            break
        pages += 1
        got, lost = pool.ingest(fetched.page, admitted=admit, hotkeys=list(metagraph.hotkeys), now=current)
        taken += got
        dropped += lost
        page = fetched.page
        # Stop when the server is not moving us forward: no cursor, or the
        # same cursor back. A page with nothing we took, whether expired,
        # already held or unreadable, still moves the cursor on, and the
        # page count and time budget bound how far one pull goes.
        if not page.next_cursor or page.next_cursor == before:
            break
    pool.settle(list(metagraph.hotkeys), current, admitted=admit)
    if pool.seen or pool.cursor is not None:
        # Saved after every pull, pages or not, so what settle took out stays
        # out across a restart, and so does a cursor that moved past pages
        # with nothing to take.
        try:
            await asyncio.to_thread(pool.save, path)
        except OSError as error:
            print(f"[validator] WARN: ledger pool state not saved: {type(error).__name__}")
    if pages:
        print(
            f"[validator] ledger: {taken} round(s) admitted, {dropped} dropped, "
            f"pooling {len(pool.entries)} validator(s)"
        )
        _log_disagreements(pool.disagreements(list(metagraph.hotkeys)))


DISAGREEMENTS_LOGGED = 5  # the strongest few; the count says how many there were


def _log_disagreements(found: Sequence[Disagreement]) -> None:
    """Name validators whose verdicts on a miner are far from the others'.
    Scores are not changed; this is for an operator to look into."""
    if not found:
        return
    print(
        f"[validator] WARN: ledger: {len(found)} validator/miner pair(s) far from the other validators' verdicts"
        + (f"; the strongest {DISAGREEMENTS_LOGGED}:" if len(found) > DISAGREEMENTS_LOGGED else ":")
    )
    for item in found[:DISAGREEMENTS_LOGGED]:
        print(
            f"[validator] WARN: ledger: validator {item.validator} passes uid {item.uid} "
            f"{item.rate:.0%} of {item.rounds} round(s); the others {item.others_rate:.0%} "
            f"of {item.others_rounds} (z={item.z:+.1f})"
        )


def _weight_observation_count(engine: EvalEngine) -> int:
    """Largest authoritative per-uid history available for weight evidence."""
    return max((len(history) for history in engine.histories.values()), default=0)


def _blocked_uids(metagraph: Any, policy: ValidatorPolicy) -> np.ndarray | None:
    """Mask over the metagraph's positions: True where the coldkey is blocked
    by release policy. A validator-permit holder or the subnet owner is never
    blocked. None when any coldkey cannot be read, so no weights are set."""
    hotkeys = list(metagraph.hotkeys)
    blocked = np.zeros(len(hotkeys), dtype=bool)
    if not policy.blocked_coldkeys:
        return blocked
    try:
        coldkeys = list(metagraph.coldkeys)
    except (AttributeError, TypeError):
        coldkeys = []
    if len(coldkeys) != len(hotkeys) or not all(isinstance(ck, str) and ck for ck in coldkeys):
        print("[validator] ERROR: metagraph coldkeys unavailable; blocked coldkeys cannot be applied, skipping weights")
        return None
    uids = [int(uid) for uid in metagraph.uids]
    permits = getattr(metagraph, "validator_permit", None)
    permits = [] if permits is None else [bool(permit) for permit in permits]
    owner = getattr(metagraph, "owner_hotkey", None)
    listed = set(policy.blocked_coldkeys)
    for position, (hotkey, coldkey) in enumerate(zip(hotkeys, coldkeys)):
        if coldkey not in listed:
            continue
        if hotkey == owner or (position < len(permits) and permits[position]):
            role = "is the subnet owner" if hotkey == owner else "holds a validator permit"
            print(f"[validator] WARN: blocked coldkey {coldkey} not applied to uid {uids[position]}: it {role}")
            continue
        blocked[position] = True
    return blocked


def _log_blocked(metagraph: Any, blocked: np.ndarray, unblocked_weights: Sequence[float]) -> None:
    """Which uids the block zeroed, by coldkey, and the weight they would have had."""
    if not blocked.any():
        return
    coldkeys = list(metagraph.coldkeys)
    uids = [int(uid) for uid in metagraph.uids]
    by_coldkey: dict[str, list[int]] = {}
    for position in np.flatnonzero(blocked):
        by_coldkey.setdefault(coldkeys[position], []).append(uids[position])
    share = float(np.sum(np.asarray(unblocked_weights, dtype=np.float64)[blocked]))
    print(
        f"[validator] blocked coldkeys: zeroed {int(blocked.sum())} uid(s) under "
        f"{len(by_coldkey)} coldkey(s); unblocked they would get {share:.2%} of weight"
    )
    for coldkey, blocked_uids in sorted(by_coldkey.items()):
        print(f"[validator]   {coldkey}: uids {blocked_uids}")


def _pooled_weights(
    engine: EvalEngine,
    pool: LedgerPool,
    hotkeys: Sequence[str],
    policy: ValidatorPolicy,
    now: float,
    admit,
    blocked: np.ndarray | None = None,
):
    """L1-normalized weights from the local window plus the admitted ledger
    rounds, ranked and normalized the same way the engine does its own scores."""
    scores = np.array(
        pool.scores(hotkeys, engine.histories, min_samples=policy.score_window_min_samples, now=now, admitted=admit),
        dtype=np.float64,
    )
    scores = zero_blocked(np.clip(np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None), blocked)
    if engine.rank_decay is not None:
        scores = rank_weights(scores, engine.rank_decay)
    total = scores.sum()
    return np.zeros_like(scores) if total <= 0.0 or not np.isfinite(total) else scores / total


def _submit_local_weights(
    validator: ValidatorNeuron,
    engine: EvalEngine,
    settings: Settings,
    *,
    log_response_repr: bool = False,
    policy: ValidatorPolicy = RELEASE_POLICY,
    pool: LedgerPool | None = None,
) -> Optional[bool]:
    """Submit normalized weights only after enough completed evidence. With
    admitted ledger rounds the window is pooled; otherwise it is local alone."""
    hotkeys = list(validator.metagraph.hotkeys)
    now = time.time()
    admit = _ledger_admission(validator.metagraph, policy)
    if pool is not None:
        pool.settle(hotkeys, now, admitted=admit)  # decide local-or-pooled on what still counts
    pooled = pool is not None and pool.active
    observations = (
        pool.observation_count(hotkeys, engine.histories, now=now, admitted=admit)
        if pooled
        else _weight_observation_count(engine)
    )
    required = policy.min_weight_observations
    if observations < required:
        print(
            f"[validator] {'pooled' if pooled else 'local'} weight evidence "
            f"{observations}/{required}; skipping submission"
        )
        return None

    blocked = _blocked_uids(validator.metagraph, policy)
    if blocked is None:
        return None

    def miner_weights(mask: np.ndarray | None):
        if pooled:
            return _pooled_weights(engine, pool, hotkeys, policy, now, admit, mask)
        return engine.get_weights(n=len(hotkeys), blocked=mask)

    weights = miner_weights(blocked)
    if blocked.any():
        _log_blocked(validator.metagraph, blocked, miner_weights(None))

    if float(sum(weights)) <= 0.0:
        print(f"[validator] {'pooled' if pooled else 'local'} miner weights are all-zero; skipping")
        return None
    uids = [int(uid) for uid in validator.metagraph.uids]
    result = validator.subtensor.set_weights(
        wallet=validator.wallet,
        netuid=settings.netuid,
        uids=uids,
        weights=[float(weight) for weight in weights],
        wait_for_inclusion=True,
        wait_for_finalization=False,
        wait_for_revealed_execution=False,
        max_attempts=1,
    )
    ok, message = _weight_result_status(result)
    failure_detail = _weight_failure_report(result, validator)
    top = max(range(len(weights)), key=lambda idx: weights[idx])
    response_detail = ""
    if log_response_repr:
        response_repr = repr(result)
        if len(response_repr) > 500:
            response_repr = response_repr[:497] + "..."
        response_detail = f" response={response_repr}"
    print(
        "[validator] set local weights "
        f"response_type={type(result).__name__}{response_detail} "
        f"ok={ok} msg={message!r} "
        f"(top uid={uids[top]} w={float(weights[top]):.4f})"
        f"{f' failure_detail={failure_detail}' if failure_detail else ''}"
    )
    return ok


def _load_scores(engine: EvalEngine, path: str) -> None:
    if not path:
        return
    try:
        with open(path, encoding="utf-8") as fh:
            state = json.load(fh)

        version = state.get("version")
        if version not in (1, 2):
            raise ValueError("unsupported score-state version")

        if version == 1:
            scores = np.asarray(state.get("scores", []), dtype=np.float64)
            if (
                scores.ndim != 1
                or not np.all(np.isfinite(scores))
                or np.any(scores < 0.0)
            ):
                raise ValueError("scores must be a finite non-negative vector")
            num_uids = int(scores.size)
        else:
            num_uids = state.get("num_uids")
            if (
                isinstance(num_uids, bool)
                or not isinstance(num_uids, int)
                or num_uids < 0
            ):
                raise ValueError("num_uids must be a non-negative integer")

        hotkeys = {
            int(uid): str(hotkey) for uid, hotkey in state.get("hotkeys", {}).items()
        }
        if any(
            uid < 0 or uid >= num_uids or not hotkey
            for uid, hotkey in hotkeys.items()
        ):
            raise ValueError("hotkey map must reference non-empty in-range UID slots")

        if version == 1:
            if any(scores[uid] > 0.0 and uid not in hotkeys for uid in range(num_uids)):
                raise ValueError("every positive score must retain its owning hotkey")
            # A scalar EMA cannot reconstruct its observations. Filling the new
            # window with that scalar preserves both the current score and the
            # intended one-slot-per-observation sensitivity during migration.
            migrated_at = engine._timestamp()
            histories = {
                uid: [(migrated_at, float(scores[uid]))] * engine.min_samples
                for uid in hotkeys
                if scores[uid] > 0.0
            }
        else:
            stored_window_seconds = state.get("window_seconds")
            if (
                isinstance(stored_window_seconds, bool)
                or not isinstance(stored_window_seconds, (int, float))
                or not np.isfinite(stored_window_seconds)
                or stored_window_seconds <= 0.0
            ):
                raise ValueError("window_seconds must be finite and positive")
            stored_max = state.get("max_samples")
            stored_min = state.get("min_samples")
            if (
                isinstance(stored_max, bool)
                or not isinstance(stored_max, int)
                or stored_max < 1
                or isinstance(stored_min, bool)
                or not isinstance(stored_min, int)
                or not 1 <= stored_min <= stored_max
            ):
                raise ValueError("stored sample bounds are invalid")
            raw_histories = state.get("histories")
            if not isinstance(raw_histories, dict):
                raise ValueError("histories must be a UID-keyed mapping")
            histories: dict[int, list[tuple[float, float]]] = {}
            for raw_uid, raw_values in raw_histories.items():
                uid = int(raw_uid)
                if uid in histories or uid < 0 or uid >= num_uids:
                    raise ValueError("history UID must be unique and in range")
                if (
                    not isinstance(raw_values, list)
                    or not raw_values
                    or len(raw_values) > stored_max
                ):
                    raise ValueError(
                        "each history must contain 1..max_samples observations"
                    )
                values: list[tuple[float, float]] = []
                for item in raw_values:
                    if not isinstance(item, list) or len(item) != 2:
                        raise ValueError(
                            "history observations must be [timestamp, payment]"
                        )
                    raw_timestamp, raw_payment = item
                    if isinstance(raw_timestamp, bool) or isinstance(
                        raw_payment, bool
                    ):
                        raise ValueError("history values must be numeric")
                    timestamp = float(raw_timestamp)
                    payment = float(raw_payment)
                    if (
                        not np.isfinite(timestamp)
                        or timestamp < 0.0
                        or not np.isfinite(payment)
                        or payment < 0.0
                    ):
                        raise ValueError(
                            "history values must be finite and non-negative"
                        )
                    values.append((timestamp, payment))
                histories[uid] = values

            # Histories are authoritative. Stored scores are for operators, so
            # malformed or stale derived values are repaired rather than
            # discarding valid histories and suppressing weights for hours.
            stored_scores = state.get("scores")
            scores_match = False
            try:
                scores = np.asarray(stored_scores, dtype=np.float64)
                if (
                    scores.ndim == 1
                    and scores.size == num_uids
                    and np.all(np.isfinite(scores))
                ):
                    expected = np.zeros(num_uids, dtype=np.float64)
                    for uid, values in histories.items():
                        expected[uid] = sum(
                            payment for _, payment in values
                        ) / max(len(values), stored_min)
                    scores_match = bool(
                        np.allclose(scores, expected, rtol=0.0, atol=1e-9)
                    )
            except (TypeError, ValueError):
                pass
            if not scores_match:
                print(
                    "[validator] WARN: persisted derived scores were stale; "
                    "recomputed from histories"
                )

            # A configured cap change intentionally keeps only the latest
            # completed-problem observations.
            histories = {
                uid: values[-engine.max_samples :]
                for uid, values in histories.items()
            }
            if any(
                sum(payment for _, payment in values) > 0.0
                and uid not in hotkeys
                for uid, values in histories.items()
            ):
                raise ValueError(
                    "every positive history must retain its owning hotkey"
                )

        # Apply only after the entire file validates. A partially parsed state
        # must not restore histories without the hotkeys needed to detect reuse.
        engine._restore(num_uids, histories, hotkeys)
        suffix = " (migrated v1)" if version == 1 else ""
        print(f"[validator] restored local scores for {num_uids} UIDs{suffix}")
        # Make legacy migration one-shot even if the validator crashes before
        # its first round callback has a chance to persist normal score state.
        if version == 1:
            _save_scores(engine, path)
    except FileNotFoundError:
        return
    except Exception as e:  # noqa: BLE001 - corrupt state starts safely at zero
        print(f"[validator] WARN: could not restore local scores ({e})")


def _save_scores(engine: EvalEngine, path: str) -> bool:
    """Persist the score window. Returns True only when the file was replaced.

    Callers that ignore the result behave exactly as before. Failure feedback
    uses it so that a round whose scores could not be written tells miners
    nothing about that round.
    """

    if not path:
        return False
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "version": 2,
                    "num_uids": int(engine.scores.size),
                    "window_seconds": engine.window_seconds,
                    "max_samples": engine.max_samples,
                    "min_samples": engine.min_samples,
                    "scores": [float(score) for score in engine.scores],
                    "histories": {
                        str(uid): list(history)
                        for uid, history in sorted(engine.histories.items())
                    },
                    "hotkeys": {str(uid): hk for uid, hk in engine.hotkeys.items()},
                },
                fh,
            )
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError as e:
        print(f"[validator] WARN: could not persist local scores ({e})")
        return False
    return True


async def _run_decentralized_validator_async(settings: Settings) -> None:
    require_secure_problem_url(
        settings.problem_server_url,
        settings.problem_server_allow_insecure_http,
    )
    policy = RELEASE_POLICY
    validator = ValidatorNeuron(settings, policy=policy)
    validator.setup_bittensor()
    _apply_weights_rate_limit(validator, settings, policy)
    engine = EvalEngine(
        len(validator.metagraph.hotkeys),
        LEGACY_SCORE_WINDOW_SECONDS,
        policy.score_window_max_samples,
        policy.score_window_min_samples,
        decay=policy.decay_nonresponders,
        rank_decay=policy.rank_decay,
    )
    _load_scores(engine, settings.validator_score_state_file)
    state_dir = Path(settings.validator_score_state_file).absolute().parent
    grading_policy = v3_round_policy(
        policy,
        dispatch_concurrency=settings.validator_dispatch_concurrency,
        grading_concurrency=_grading_concurrency(settings, policy, state_dir),
    )
    diagnostics = EvaluationLog(
        str(state_dir / "v3_evaluations.jsonl")
        if settings.validator_diagnostics_file is None
        else settings.validator_diagnostics_file
    )

    async with httpx.AsyncClient(transport=_validator_http_transport(settings)) as http:
        client = V3ProblemServerClient(
            settings.problem_server_url,
            validator.wallet,
            http,
            allow_insecure_http=settings.problem_server_allow_insecure_http,
            timeout_s=settings.problem_server_request_timeout_s,
            max_response_bytes=policy.v3_problem_response_read_bytes,
        )
        dispatch_policy_logged = False
        send_gate = SendGate(settings.validator_send_concurrency)
        ledger = (
            RoundLedger(validator.wallet, state_dir / "feedback-outbox")
            if validator.wallet is not None
            else None
        )
        pool = LedgerPool(
            own_hotkey=str(validator.wallet.hotkey.ss58_address) if validator.wallet is not None else "",
            cap_per_validator=policy.v3_pool_cap_per_validator,
            window_s=policy.v3_pool_window_s,
            speed_half_life_ms=policy.payment_speed_half_life_ms,
            speed_floor=policy.payment_speed_floor,
        )
        pool_path = state_dir / "ledger_pool.json"
        if pool.load(pool_path, now=time.time()):
            print(f"[validator] ledger pool restored: {len(pool.entries)} validator(s) in the window")
        offer_state: dict[str, list[tuple[int, str]] | None] = {"order": None}

        async def round_callback(v: ValidatorNeuron) -> dict[int, float]:
            nonlocal dispatch_policy_logged
            await asyncio.to_thread(v.metagraph.sync, subtensor=v.subtensor)
            engine.resize(len(v.metagraph.hotkeys))
            engine.sync({uid: hk for uid, hk in enumerate(v.metagraph.hotkeys)})
            live_solvers = _solver_clients(v, v.wallet, settings, http, gate=send_gate)
            eligible = eligible_miners(
                [(solver.uid, solver.hotkey) for solver in live_solvers],
                validator_permits=getattr(v.metagraph, "validator_permit", None),
                validator_trust=getattr(v.metagraph, "validator_trust", None),
                owner_hotkey=getattr(v.metagraph, "owner_hotkey", None),
            )
            offered = next_offer(offer_state["order"], eligible)
            offer_state["order"] = offered  # reused until a round completes
            if not offered:
                print(
                    "[validator] no lease: no eligible miners to offer "
                    f"(serving={len(live_solvers)}, eligible after excluding the owner and validating UIDs=0)"
                )
                return {}
            offered_set = set(offered)
            solvers = [s for s in live_solvers if (s.uid, s.hotkey) in offered_set]
            if not dispatch_policy_logged:
                print(
                    "[validator] V3 dispatch offers a random subset of serving miners; "
                    f"serving={len(live_solvers)} offered={len(offered)}"
                )
                dispatch_policy_logged = True
            result = await evaluate_round(
                client,
                http,
                solvers,
                grading_policy,
                cache_dir=state_dir / "v3-workspace-cache",
                work_dir=state_dir / "v3-rounds",
                candidates=offered,
                ledger=ledger,
            )
            summary = dispatch_summary(result)
            if summary:
                try:
                    print(f"[validator] {summary}")
                except (OSError, ValueError):
                    pass  # a journal that cannot take the line must not cost the round its scores
            if result.status == "completed" or result.reason_code is RoundReason.QUORUM_NOT_MET:
                # A completed round earns a fresh draw. So does a quorum
                # failure: that is decided by the miners' own responses against
                # a threshold fixed by release policy, not by the server, and
                # keeping the order would retry the same silent prefix forever. Any other
                # abandoned or rejected lease keeps the order, so nothing the
                # server does to a lease can buy it a different one.
                offer_state["order"] = None
            completed = int(result.status == "completed")
            if result.status == "completed":
                if not apply_round_scores(
                    result,
                    engine,
                    active_hotkeys={solver.uid: solver.hotkey for solver in live_solvers},
                    speed_half_life_ms=policy.payment_speed_half_life_ms,
                    speed_floor=policy.payment_speed_floor,
                ):
                    print("[validator] round not scored: no miner passed")
            elif result.status == "unavailable":
                wait = lease_deferral_s(result.retry_after_s)
                print(
                    f"[validator] no lease: {result.reason or result.reason_code} "
                    + (f"(next attempt in {wait}s)" if wait is not None else "(next attempt at the next round)")
                )
                if wait is not None:
                    v.defer_rounds_until(next_lease_not_before(wait))
            elif result.status == "abandoned":
                print(f"[validator] WARN: V3 round abandoned ({result.reason})")
            saved = _save_scores(engine, settings.validator_score_state_file)
            try:
                if not diagnostics.record_round(result, str(v.wallet.hotkey.ss58_address)):
                    print("[validator] WARN: local evaluation diagnostics could not be written")
            except Exception:  # noqa: BLE001 - diagnostics must not interrupt validation
                print("[validator] WARN: local evaluation diagnostics could not be written")
            if saved and settings.validator_failure_notices:
                try:
                    await send_failure_notices(
                        result,
                        live_solvers,
                        wallet=v.wallet,
                        http=http,
                        include_details=settings.validator_failed_check_details,
                    )
                except Exception:  # noqa: BLE001 - feedback never interrupts validation
                    print("[validator] WARN: failure notices could not be sent")
            if saved and result.status == "completed":
                # Pull the ledger once per completed round; an incomplete round
                # makes no further requests, as before.
                try:
                    await _sync_pool(pool, client, v.metagraph, policy, pool_path)
                except Exception as error:  # noqa: BLE001 - pooling never interrupts validation
                    print(f"[validator] WARN: ledger sync failed: {type(error).__name__}")
            if saved and settings.validator_trace_check_url:
                try:
                    await send_trace_checks(
                        result,
                        wallet=v.wallet,
                        http=http,
                        url=settings.validator_trace_check_url,
                        service_hotkey=settings.validator_trace_check_hotkey,
                        rate=settings.validator_trace_check_rate,
                    )
                except Exception:  # noqa: BLE001 - spot checks never interrupt validation
                    print("[validator] WARN: trace checks could not be sent")
            print(f"[validator] locally evaluated {completed} challenges")
            return {uid: float(score) for uid, score in enumerate(engine.scores)}

        weight_response_logged = False

        def weight_setter(v: ValidatorNeuron) -> None:
            nonlocal weight_response_logged
            result = _submit_local_weights(
                v,
                engine,
                settings,
                log_response_repr=not weight_response_logged,
                pool=pool,
            )
            if result is not None:
                weight_response_logged = True

        validator.set_round_callback(round_callback)
        validator.set_weight_setter(weight_setter)
        sender = asyncio.create_task(ledger.run(client)) if ledger is not None else None
        try:
            await validator.run()
        finally:
            if sender is not None:
                sender.cancel()  # before the HTTP client closes; kept rounds wait for next time
                await asyncio.gather(sender, return_exceptions=True)


# The longest a server "retry later" reply may silence leasing. A server that
# wants a longer pause is simply asked again after this; obeying an arbitrary
# value once left a validator idle for hours while its weight loop looked fine.
MAX_LEASE_DEFERRAL_S = 900


def lease_deferral_s(retry_after_s: int | None) -> int | None:
    """How long to defer the next lease for a server-directed pause, or None."""
    if retry_after_s is None:
        return None
    return max(0, min(int(retry_after_s), MAX_LEASE_DEFERRAL_S))


def run_decentralized_validator(settings: Optional[Settings] = None) -> None:
    settings = settings or get_settings()
    if not settings.problem_server_url:
        raise SystemExit("V3 decentralized evaluation requires PROBLEM_SERVER_URL")
    asyncio.run(_run_decentralized_validator_async(settings))
