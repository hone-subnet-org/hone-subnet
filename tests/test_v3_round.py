from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import os
import stat
import time
from pathlib import Path

import httpx
import pytest

from rlvr import protocol
from rlvr.policy import RELEASE_POLICY
from rlvr.scoring.eval_engine import EvalEngine
from rlvr.v3 import pool as pool_module
from rlvr.v3.api import (
    EPISTULA_HEADERS,
    FEEDBACK_LATENCY_MAX_MS,
    ChallengeFeedbackRequest,
    ChallengeFeedbackResponse,
    CommitRevealResponse,
    LeaseResponse,
    LedgerPage,
    LedgerRound,
    MinerSubmission,
    MinerTaskResponse,
    SignedRound,
    derive_miner_request_id,
)
from rlvr.v3.archive import ArchiveLimits
from rlvr.v3.artifacts import ArtifactGrant, ArtifactRef
from rlvr.v3.client import V3ProblemServerClient
from rlvr.v3.diagnostics import round_records
from rlvr.v3.grading import EvaluationResult
from rlvr.v3.identity import compute_task_id
from rlvr.v3.ledger import RoundLedger
from rlvr.v3.patch import PatchLimits
from rlvr.v3.pool import LedgerPool
from rlvr.v3.reasons import MinerReason, RoundReason, Stage
from rlvr.v3.round import (
    MinerEvaluation,
    RoundPolicy,
    RoundResult,
    _remove_tree,
    _send_diagnostic_feedback,
    apply_round_scores,
    compute_round_payments,
    evaluate_round,
)
from rlvr.v3.script import ScriptLimits
from rlvr.v3.submission import SubmissionLimits
from rlvr.v3.supervisor import SupervisorPolicy
from rlvr.v3.tree import TreeLimits
from rlvr.v3.verdicts import verify_round
from tests.test_v3_api import lease, slot_set
from tests.test_v3_archive import compress, make_tar


@pytest.mark.parametrize("locked_mode", [0o000, 0o555])
def test_remove_tree_handles_locked_directories_without_following_symlinks(
    tmp_path, locked_mode
):
    victim = tmp_path / "victim"
    victim.write_bytes(b"secret")
    victim.chmod(0o600)
    root = tmp_path / "hone-v3-round-test"
    locked = root / "locked"
    locked.mkdir(parents=True)
    (locked / "file").write_bytes(b"x")
    os.symlink(victim, locked / "link")
    locked.chmod(locked_mode)

    _remove_tree(root)

    assert not root.exists()
    assert victim.read_bytes() == b"secret"
    assert stat.S_IMODE(victim.stat().st_mode) == 0o600


def test_remove_tree_handles_deep_directories(tmp_path):
    root = tmp_path / "hone-v3-round-deep"
    root.mkdir()
    original = os.open(".", os.O_RDONLY)
    try:
        os.chdir(root)
        for _ in range(1_500):
            os.mkdir("a")
            os.chdir("a")
    finally:
        os.fchdir(original)
        os.close(original)

    _remove_tree(root)
    assert not root.exists()


def test_feedback_is_skipped_without_grants_and_failures_are_diagnostic():
    class Client:
        calls = 0

        async def feedback(self, request):
            self.calls += 1
            raise RuntimeError("offline")

    client = Client()
    assert asyncio.run(
        _send_diagnostic_feedback(client, "challenge", "a" * 64, [], [])
    )
    assert client.calls == 0

    evaluation = MinerEvaluation(
        7,
        "hk-7",
        1,
        EvaluationResult("passed", "", (), None),
        2,
    )
    assert not asyncio.run(
        _send_diagnostic_feedback(
            client,
            "challenge",
            "a" * 64,
            [
                ArtifactGrant(
                    uid=7,
                    hotkey="hk-7",
                    upload_id="upload",
                    sha256="b" * 64,
                    size_bytes=1,
                    format="unified_diff_v1",
                    read_url="https://uploads.invalid/read",
                )
            ],
            [evaluation],
        )
    )


class Solver:
    in_flight = 0
    peak = 0  # how many solvers were being dispatched to at the same time
    latency_ms = 10

    def __init__(self, uid, hotkey, content):
        self.uid = uid
        self.hotkey = hotkey
        self.content = content

    async def solve_v3(self, task):
        Solver.in_flight += 1
        Solver.peak = max(Solver.peak, Solver.in_flight)
        try:
            await asyncio.sleep(0.05)  # long enough for concurrent dispatches to overlap
        finally:
            Solver.in_flight -= 1
        response = MinerTaskResponse(
            protocol_version=3,
            challenge_id=task.challenge_id,
            task_id=task.task_id,
            response_type="repository_patch_v1",
            submission={
                "artifact_role": "patch",
                "artifact_format": "unified_diff_v1",
                "upload_id": task.slots.submission.upload_id,
                "sha256": hashlib.sha256(self.content).hexdigest(),
                "size_bytes": len(self.content),
            },
            trajectory={
                "artifact_role": "trajectory",
                "artifact_format": "trajectory_v1",
                "upload_id": task.slots.trajectory.upload_id,
                "sha256": hashlib.sha256(b"trajectory").hexdigest(),
                "size_bytes": len(b"trajectory"),
            },
        )
        body = response.model_dump_json()
        return MinerSubmission(
            uid=self.uid,
            hotkey=self.hotkey,
            request_id=derive_miner_request_id(task.challenge_id, self.uid, self.hotkey),
            response_body=body,
            response_headers={name: "value" for name in EPISTULA_HEADERS},
            error="",
            latency_ms=self.latency_ms,
        ), response


class Stream(httpx.AsyncByteStream):
    def __init__(self, content):
        self.content = content

    async def __aiter__(self):
        yield self.content


def streamed(content):
    return httpx.Response(200, stream=Stream(content))


def artifact_ref(role, tar_bytes, compressed):
    return ArtifactRef(
        artifact_role=role,
        artifact_format="tar_zst_v1",
        sha256=hashlib.sha256(compressed).hexdigest(),
        compressed_size_bytes=len(compressed),
        expanded_size_bytes=len(tar_bytes),
    )


def policy(tmp_path):
    limits = ArchiveLimits(1 << 20, 1 << 20, 1 << 20, 100, 1024, 8 << 20)
    return RoundPolicy(
        workspace_archive=limits,
        verifier_archive=limits,
        submissions=SubmissionLimits(1024, 1024),
        tree=TreeLimits(100, 1 << 20, 1 << 20, 1024),
        patch=PatchLimits(1024, 5),
        script=ScriptLimits(1024),
        supervisor=SupervisorPolicy(
            image="registry.invalid/profile@sha256:" + "a" * 64,
            candidate_uid=65534,
            candidate_gid=65534,
            memory_bytes=256 << 20,
            cpus=1,
            pids_limit=64,
            tmpfs_bytes=64 << 20,
            max_file_bytes=1 << 20,
            watchdog_slack_s=2,
            max_workspace_bytes=1 << 30,
        ),
        docker_binary=str(tmp_path / "docker"),
        artifact_origins=frozenset({"https://uploads.invalid:443"}),
        execution_profile_id="repo-polyglot-v1",
        verifier_policy="command-gold-digest-v1",
        dispatch_concurrency=4,
    )


@pytest.mark.parametrize("submission_download_fails,checker_times_out,round_fault,grading_concurrency", [
    (False, False, None, 1), (False, False, None, 2), (False, False, None, 3),
    (True, False, None, 1), (False, True, None, 1), (True, True, None, 1),
    *[(False, False, fault, 1) for fault in (
        "cleanup", "quorum", "commit", "reveal", "expired", "verifier_download",
        "manifest", "workspace_download", "workspace_extract", "materialize",
        "format", "grant", "grade_infrastructure", "grade_exception", "temporary_directory",
        "pool_mismatch", "pool_skip", "pool_short", "quorum_mismatch", "lease_short", "lease_short_at_dispatch",
    )],
    (False, False, "grade_exception", 3),
])
def test_complete_synthetic_round_has_pass_fail_malformed_and_no_response(
    tmp_path, monkeypatch, submission_download_fails, checker_times_out, round_fault, grading_concurrency
):
    workspace_tar = make_tar([("repo", "dir", b"", 0o755), ("repo/a.txt", "file", b"a", 0o644)])
    workspace_blob = compress(workspace_tar)
    manifest = {
        "manifest_version": 1,
        "task_type": "repository_patch_v1",
        "setup": None,
        "checks": [{
            "check_id": "check",
            "kind": "inspection",
            "argv": ["/usr/bin/true"],
            "timeout_s": 1,
            "max_stdout_bytes": 100,
            "max_stderr_bytes": 100,
            "expect": {"exit_code": 0, "stdout": "gold/out", "stderr": None},
        }],
    }
    verifier_tar = make_tar([
        ("manifest.json", "file", json.dumps(manifest).encode(), 0o644),
        ("checks", "dir", b"", 0o755),
        ("gold", "dir", b"", 0o755),
        ("gold/out", "file", b"", 0o644),
    ])
    verifier_blob = compress(verifier_tar)
    contents = {1: b"pass", 2: b"fail", 3: b"malformed"}
    workspace_ref = artifact_ref("workspace", workspace_tar, workspace_blob)
    verifier_ref = artifact_ref("verifier", verifier_tar, verifier_blob)
    base = lease()
    task_identity = base["identity"].model_copy(
        update={
            "workspace_sha256": workspace_ref.sha256,
            "verifier_sha256": verifier_ref.sha256,
        }
    )
    task_id = compute_task_id(task_identity)
    slots = []
    for uid in range(1, 5):
        current = slot_set(uid=uid, hotkey=f"hk-{uid}", prefix=f"u{uid}")
        slots.append(current.model_validate({
            "submission": current.submission.model_dump() | {"task_id": task_id},
            "trajectory": current.trajectory.model_dump() | {"task_id": task_id},
        }))
    lease_fields = lease(
        identity=task_identity,
        task_id=task_id,
        slot_pool=slots,
        commit_min_signed_responses=4 if round_fault == "quorum" else 3,
        workspace=workspace_ref,
        verifier=verifier_ref,
        expires_at=(
            int(time.time()) + 60 if round_fault == "lease_short"
            else int(time.time()) + 900 if round_fault == "lease_short_at_dispatch"
            else 2**53 - 1
        ),
    )
    leased = LeaseResponse(**lease_fields)
    feedback_requests = []
    lease_bodies = []

    async def handler(request):
        path = request.url.path
        if request.method == "POST" and path == "/v3/challenges/lease":
            body = json.loads(await request.aread())
            lease_bodies.append(body)
            return httpx.Response(200, content=leased.model_dump_json())
        if request.method == "POST" and path == "/v3/challenges/commit":
            if round_fault == "commit":
                return httpx.Response(403)
            grants = [
                {
                    "uid": uid,
                    "hotkey": f"hk-{uid}",
                    "upload_id": f"u{uid}-submission",
                    "sha256": "0" * 64 if round_fault == "grant" else hashlib.sha256(contents[uid]).hexdigest(),
                    "size_bytes": len(contents[uid]),
                    "format": "bash_script_v1" if round_fault == "format" else "unified_diff_v1",
                    "read_url": f"https://uploads.invalid/submission-{uid}",
                }
                for uid in contents
            ]
            response = CommitRevealResponse(
                protocol_version=3,
                challenge_id=leased.challenge_id,
                task_id="0" * 64 if round_fault == "reveal" else leased.task_id,
                verifier=verifier_ref,
                verifier_policy="command-gold-digest-v1",
                verifier_url="https://uploads.invalid/verifier",
                grading_expires_at=1 if round_fault == "expired" else 2**53 - 1,
                submission_grants=grants,
                artifact_failures=[{"uid": 4, "hotkey": "hk-4", "reason": "artifact_invalid"}],
            )
            return httpx.Response(200, content=response.model_dump_json())
        if request.method == "POST" and path == "/v3/challenges/feedback":
            feedback_requests.append(
                ChallengeFeedbackRequest.model_validate_json(await request.aread())
            )
            response = ChallengeFeedbackResponse(
                protocol_version=3,
                challenge_id=leased.challenge_id,
                task_id=leased.task_id,
            )
            return httpx.Response(200, content=response.model_dump_json())
        if path == "/workspace":
            if round_fault == "workspace_download":
                return httpx.Response(503)
            return streamed(workspace_blob)
        if path == "/verifier":
            if round_fault == "verifier_download":
                return httpx.Response(503)
            return streamed(verifier_blob)
        if path.startswith("/submission-"):
            return streamed(contents[int(path.rsplit("-", 1)[1])])
        return httpx.Response(404)

    import threading

    in_flight, peak, gate = [0], [0], threading.Lock()

    def fake_grade(workspace, patch, *args, **kwargs):
        with gate:
            in_flight[0] += 1
            peak[0] = max(peak[0], in_flight[0])
        try:
            time.sleep(0.1)  # long enough for concurrent gradings to overlap
            return fake_grade_outcome(workspace, patch, *args, **kwargs)
        finally:
            with gate:
                in_flight[0] -= 1

    def fake_grade_outcome(workspace, patch, *args, **kwargs):
        if patch == b"pass":
            return EvaluationResult("passed", "", (), None)
        if patch == b"fail":
            if round_fault == "grade_exception":
                raise RuntimeError("fixture grading exception")
            if round_fault == "grade_infrastructure":
                return EvaluationResult(
                    "abandoned", "verifier is unavailable", (), None,
                    RoundReason.VERIFIER_UNAVAILABLE, Stage.CHECK,
                )
            if checker_times_out:
                from rlvr.v3.grading import _run_checks
                from rlvr.v3.shadow import tree_files
                from rlvr.v3.supervisor import ContainerResult

                monkeypatch.setattr(
                    "rlvr.v3.grading.run_container",
                    lambda *_args: ContainerResult(124, False, True, b"", b"", False, False),
                )
                _, manifest, verifier, supervisor, tree, _, docker, prefix = args
                return _run_checks(
                    workspace=workspace, host_work_base=workspace, result_tree=workspace,
                    work_base="/work", manifest=manifest, verifier_dir=verifier,
                    supervisor_policy=supervisor, tree_limits=tree, docker_binary=docker,
                    run_prefix=prefix, script_exit_code=None, baseline=tree_files(workspace),
                )
            return EvaluationResult("failed", "tests failed", (), None)
        return EvaluationResult("rejected", "patch was rejected", (), None)

    monkeypatch.setattr("rlvr.v3.round.evaluate_repository", fake_grade)
    if round_fault in {"manifest", "workspace_extract", "materialize", "temporary_directory"}:
        from rlvr.v3.manifest import ManifestError
        from rlvr.v3.workspace import WorkspaceError

        function, error = {
            "manifest": ("load_manifest", ManifestError),
            "workspace_extract": ("ensure_cached_workspace", WorkspaceError),
            "materialize": ("materialize_workspace", WorkspaceError),
            "temporary_directory": ("tempfile.TemporaryDirectory", OSError),
        }[round_fault]

        def injected_fault(*_args, **_kwargs):
            raise error("fixture exception details must not be logged")

        monkeypatch.setattr(f"rlvr.v3.round.{function}", injected_fault)
    cleaned_workspaces = []
    if round_fault in {"cleanup", "grade_exception"}:
        def failing_cleanup(path):
            if path.name == "miner-2" and round_fault == "cleanup":
                raise RuntimeError("fixture cleanup failure")
            _remove_tree(path)
            cleaned_workspaces.append(path.name)

        monkeypatch.setattr("rlvr.v3.round._remove_tree", failing_cleanup)
    if submission_download_fails:
        async def fail_download(*_args, **_kwargs):
            raise httpx.ConnectError("storage unavailable")

        monkeypatch.setattr("rlvr.v3.round.fetch_submission", fail_download)
    if round_fault == "lease_short_at_dispatch":
        # the workspace download "takes" 400 s: the first clock read is the lease check, later ones are after it
        from types import SimpleNamespace

        real_now, reads = time.time(), [0]

        def slow_clock():
            reads[0] += 1
            return real_now + (0 if reads[0] == 1 else 400)

        monkeypatch.setattr("rlvr.v3.round.time", SimpleNamespace(time=slow_clock, monotonic=time.monotonic))
    stale_cache = tmp_path / "cache" / ("f" * 64)
    stale_cache.mkdir(parents=True)
    (stale_cache / "old").write_bytes(b"old")

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = V3ProblemServerClient("https://problems.invalid", "validator", http, retries=1)
            return await evaluate_round(
                client,
                http,
                [Solver(uid, f"hk-{uid}", contents[uid]) for uid in contents],
                dataclasses.replace(policy(tmp_path), grading_concurrency=grading_concurrency,
                                    # one case dispatches with a fan-out of 1: the round must still contact every offered miner at once
                                    dispatch_concurrency=1 if grading_concurrency == 3 else 4,
                                    # the policy quorum matches the lease (3, or 4 in the "quorum" case)
                                    # except in the "quorum_mismatch" case, where the lease says 3 and policy 2
                                    commit_quorum={"quorum_mismatch": 2, "quorum": 4}.get(round_fault, 3)),
                cache_dir=tmp_path / "cache",
                work_dir=tmp_path / "work",
                # uid 4 is offered but not serving. "pool_mismatch": uid 4 not offered at all.
                # "pool_skip": uid 9 offered first, so a pool of 1-4 means the server skipped it.
                candidates=(
                    [(uid, f"hk-{uid}") for uid in range(1, 4)] if round_fault == "pool_mismatch"
                    else [(9, "hk-9"), *((uid, f"hk-{uid}") for uid in range(1, 5))] if round_fault == "pool_skip"
                    else [*((uid, f"hk-{uid}") for uid in range(1, 5)), (9, "hk-9")] if round_fault == "pool_short"
                    else [(uid, f"hk-{uid}") for uid in range(1, 5)]
                ),
            )

    Solver.in_flight, Solver.peak = 0, 0
    result = asyncio.run(go())
    if not (round_fault or submission_download_fails or checker_times_out):
        assert Solver.peak == 3  # uids 1-3 serve and were dispatched to together, whatever the fan-out setting
    expected_offer = {"pool_mismatch": [1, 2, 3], "pool_skip": [9, 1, 2, 3, 4], "pool_short": [1, 2, 3, 4, 9]}.get(round_fault, [1, 2, 3, 4])
    assert [c["uid"] for c in lease_bodies[0]["candidates"]] == expected_offer
    assert lease_bodies[0]["miners_per_task"] == policy(tmp_path).miners_per_task  # the validator names its pool size
    if not (round_fault or submission_download_fails or checker_times_out):
        assert peak[0] == min(grading_concurrency, 3)  # three graded miners, bounded by the pool
    if round_fault:
        expected = {
            "cleanup": (RoundReason.CLEANUP_FAILED, Stage.CLEANUP),
            "pool_mismatch": (RoundReason.SLOT_POOL_MISMATCH, Stage.LEASE),
            "pool_skip": (RoundReason.SLOT_POOL_MISMATCH, Stage.LEASE),
            "pool_short": (RoundReason.SLOT_POOL_MISMATCH, Stage.LEASE),  # 5 offered, policy says 32, only 4 issued
            "quorum_mismatch": (RoundReason.LEASE_QUORUM_MISMATCH, Stage.LEASE),  # the lease says 3, policy says 2
            "lease_short": (RoundReason.LEASE_TOO_SHORT, Stage.LEASE),  # 60 s left, policy wants 600
            "lease_short_at_dispatch": (RoundReason.LEASE_TOO_SHORT, Stage.DISPATCH),  # 900 s at lease, 500 s by dispatch
            "quorum": (RoundReason.QUORUM_NOT_MET, Stage.DISPATCH),
            "commit": (RoundReason.COMMIT_FAILED, Stage.COMMIT),
            "reveal": (RoundReason.REVEAL_MISMATCH, Stage.COMMIT),
            "expired": (RoundReason.GRADING_EXPIRED, Stage.COMMIT),
            "verifier_download": (RoundReason.VERIFIER_DOWNLOAD_FAILED, Stage.VERIFIER_DOWNLOAD),
            "manifest": (RoundReason.VERIFIER_INVALID, Stage.VERIFIER_MANIFEST),
            "workspace_download": (RoundReason.WORKSPACE_DOWNLOAD_FAILED, Stage.WORKSPACE_DOWNLOAD),
            "workspace_extract": (RoundReason.WORKSPACE_EXTRACTION_FAILED, Stage.WORKSPACE_EXTRACTION),
            "materialize": (RoundReason.WORKSPACE_MATERIALIZATION_FAILED, Stage.WORKSPACE_MATERIALIZATION),
            "format": (RoundReason.SUBMISSION_FORMAT_MISMATCH, Stage.COMMIT),
            "grant": (RoundReason.SUBMISSION_GRANT_MISMATCH, Stage.COMMIT),
            "grade_infrastructure": (RoundReason.VERIFIER_UNAVAILABLE, Stage.CHECK),
            "grade_exception": (RoundReason.VALIDATOR_ERROR, Stage.GRADING),
            "temporary_directory": (RoundReason.WORKSPACE_MATERIALIZATION_FAILED, Stage.WORKSPACE_MATERIALIZATION),
        }[round_fault]
        assert result.status == "abandoned" and result.evaluations == ()
        assert (result.reason_code, result.stage) == expected
        assert feedback_requests == []
        engine = EvalEngine(6, 1, 200, 4)
        engine.update({1: 1.0}, hotkeys={1: "hk-1"}, dispatched={1})
        before = repr(engine.histories)
        assert not apply_round_scores(
            result, engine, active_hotkeys={uid: f"hk-{uid}" for uid in (1, 2, 3, 4)},
            speed_half_life_ms=180_000, speed_floor=0.95,
        )
        assert repr(engine.histories) == before
        records = list(round_records(result, "validator"))
        assert len(records) == 5 and all(record["score_effect"] == "unchanged" for record in records)
        if round_fault == "grade_exception":
            assert "miner-2" in cleaned_workspaces
            assert result.reason == "validator failed during grading (RuntimeError)"
        if round_fault in {"cleanup", "grade_infrastructure", "grade_exception"} and grading_concurrency == 1:
            by_uid = {record["uid"]: record for record in records[1:]}
            assert by_uid[1]["status"] == "passed"
            if round_fault == "grade_exception":
                assert by_uid[2]["status"] == "not_evaluated"  # grading itself blew up
            else:
                assert by_uid[2]["status"] != "not_evaluated"  # its own result is still recorded
            assert by_uid[3]["status"] == "not_evaluated"  # nothing starts after the round is dead
            assert by_uid[3]["checks_skipped"] == 1
        return
    if submission_download_fails:
        assert result.status == "abandoned"
        assert result.reason == "submission download failed"
        assert result.reason_code == RoundReason.SUBMISSION_DOWNLOAD_FAILED
        assert feedback_requests == []
        return
    assert result.reason == ""
    assert result.status == "completed"
    records = list(round_records(result, "validator"))
    missing = next(record for record in records[1:] if record["uid"] == 4)
    assert missing["reason_code"] == MinerReason.ARTIFACT_INVALID.value
    assert missing["dispatch_reason_code"] == MinerReason.NOT_SERVING.value
    assert [item.result.status for item in result.evaluations] == [
        "passed", "failed", "rejected", "rejected"
    ]
    by_uid = {item.uid: item for item in result.evaluations}
    for uid in (1, 2, 3):  # granted: the authenticated trajectory reference travels with the evaluation
        assert by_uid[uid].trajectory is not None
        assert by_uid[uid].trajectory.artifact_role == "trajectory"
    assert by_uid[4].trajectory is None  # rejected at commit: no trusted trajectory
    assert not stale_cache.exists()
    assert len(feedback_requests) == 1
    assert {item.uid for item in feedback_requests[0].verdicts} == {1, 2, 3}
    assert {item.uid: item.passed for item in feedback_requests[0].verdicts} == {
        1: True,
        2: False,
        3: False,
    }
    assert all(
        type(item.grading_duration_ms) is int and item.grading_duration_ms >= 0
        for item in feedback_requests[0].verdicts
    )
    assert {item.uid: item.response_latency_ms for item in feedback_requests[0].verdicts} == {
        uid: by_uid[uid].latency_ms for uid in (1, 2, 3)
    }
    assert {item.uid: item.reason_code for item in feedback_requests[0].verdicts} == {
        1: None,
        2: by_uid[2].result.reason_code,
        3: by_uid[3].result.reason_code,
    }
    payments = compute_round_payments(
        result, speed_half_life_ms=180_000, speed_floor=0.95
    )
    assert payments[1] == 1.0
    assert all(payments[uid] == 0.0 for uid in (2, 3, 4))
    engine = EvalEngine(6, 1, 200, 4)
    assert apply_round_scores(
        result,
        engine,
        active_hotkeys={uid: f"hk-{uid}" for uid in (1, 2, 3, 4, 5)},
        speed_half_life_ms=180_000,
        speed_floor=0.95,
    )
    assert engine.histories[1][-1][1] == 1.0
    assert all(engine.histories[uid][-1][1] == 0.0 for uid in (2, 3, 4))


def test_payments_reward_relative_speed_among_passing_miners():
    def passed(uid, latency_ms):
        return MinerEvaluation(uid, f"hk-{uid}", latency_ms, EvaluationResult("passed", "", (), None))

    failed = MinerEvaluation(4, "hk-4", 1, EvaluationResult("failed", "x", (), None))
    result = RoundResult(
        "completed", "",
        (passed(1, 1_000), passed(2, 1_000 + 180_000), passed(3, 1_000 + 360_000), failed),
    )
    payments = compute_round_payments(result, speed_half_life_ms=180_000, speed_floor=0.5)
    assert payments[1] == 1.0  # fastest passing miner, not the fastest miner
    assert payments[2] == pytest.approx(0.75)  # one half-life behind: floor + half the rest
    assert payments[3] == pytest.approx(0.625)  # two half-lives behind
    assert payments[4] == 0.0
    assert payments[1] > payments[2] > payments[3] > payments[4]

    far_behind = RoundResult("completed", "", (passed(1, 1), passed(2, 10**9)))
    slow = compute_round_payments(far_behind, speed_half_life_ms=180_000, speed_floor=0.95)
    assert slow[2] == pytest.approx(0.95)  # the floor bounds what slowness can cost


def test_the_release_policy_pays_every_pass_in_full_whatever_its_speed():
    def passed(uid, latency_ms):
        return MinerEvaluation(uid, f"hk-{uid}", latency_ms, EvaluationResult("passed", "", (), None))

    release = {
        "speed_half_life_ms": RELEASE_POLICY.payment_speed_half_life_ms,
        "speed_floor": RELEASE_POLICY.payment_speed_floor,
    }
    failed = MinerEvaluation(4, "hk-4", 1, EvaluationResult("failed", "x", (), None))
    result = RoundResult("completed", "", (passed(1, 1), passed(2, 180_000), passed(3, 10**9), passed(5, 0), failed))
    payments = compute_round_payments(result, **release)
    assert payments == {1: 1.0, 2: 1.0, 3: 1.0, 5: 1.0, 4: 0.0}  # the speed factor is off: a pass is a pass
    unusable = RoundResult("completed", "", (passed(1, 0), passed(2, 0)))  # no usable latency at all
    assert compute_round_payments(unusable, **release) == {1: 1.0, 2: 1.0}


def test_scoring_ignores_stale_or_unknown_registrations():
    engine = EvalEngine(4, 1, 200, 4)
    engine.set_hotkeys({1: "current-1", 2: "current-2"})
    result = RoundResult(
        "completed",
        "",
        (
            MinerEvaluation(1, "stale-1", 10, EvaluationResult("passed", "", (), None)),
            MinerEvaluation(9, "unknown", 10, EvaluationResult("passed", "", (), None)),
        ),
    )
    assert apply_round_scores(
        result,
        engine,
        active_hotkeys={1: "current-1", 2: "current-2"},
        speed_half_life_ms=180_000,
        speed_floor=0.95,
    )
    assert engine.hotkeys[1] == "current-1"
    assert not engine.histories


def test_a_round_nobody_passed_changes_no_score():
    def evaluation(uid, status):
        return MinerEvaluation(uid, f"hk-{uid}", 10, EvaluationResult(status, "" if status == "passed" else "x", (), None))

    engine = EvalEngine(6, 1, 200, 4)
    engine.update({uid: 1.0 for uid in (1, 2, 5)}, hotkeys={uid: f"hk-{uid}" for uid in (1, 2, 5)}, dispatched={1, 2, 5})
    before = repr(engine.histories)
    active = {uid: f"hk-{uid}" for uid in (1, 2, 3)}  # uid 5 is no longer serving
    nobody = RoundResult("completed", "", (evaluation(1, "failed"), evaluation(2, "rejected"), evaluation(3, "failed")))

    assert not nobody.scored
    assert not apply_round_scores(nobody, engine, active_hotkeys=active, speed_half_life_ms=180_000, speed_floor=0.95)
    assert repr(engine.histories) == before  # no zeros, not even for the miner that stopped serving

    someone = RoundResult("completed", "", (evaluation(1, "failed"), evaluation(2, "passed"), evaluation(3, "failed")))
    assert someone.scored
    assert apply_round_scores(someone, engine, active_hotkeys=active, speed_half_life_ms=180_000, speed_floor=0.95)
    assert [engine.histories[uid][-1][1] for uid in (1, 2, 3, 5)] == [0.0, 1.0, 0.0, 0.0]


def test_feedback_verdicts_carry_latency_and_reason_from_the_evaluation():
    class Client:
        request = None

        async def feedback(self, request):
            self.request = request
            return True

    def grant(uid):
        return ArtifactGrant(
            uid=uid,
            hotkey=f"hk-{uid}",
            upload_id="upload",
            sha256="b" * 64,
            size_bytes=1,
            format="unified_diff_v1",
            read_url="https://uploads.invalid/read",
        )

    def evaluation(uid, latency, status, code):
        return MinerEvaluation(
            uid, f"hk-{uid}", latency, EvaluationResult(status, "" if status == "passed" else "why", (), None, code), 3
        )

    client = Client()
    assert asyncio.run(
        _send_diagnostic_feedback(
            client,
            "challenge",
            "a" * 64,
            [grant(uid) for uid in range(1, 8)],
            [
                evaluation(1, 1_234, "passed", None),
                evaluation(2, 5, "failed", MinerReason.CHECK_FAILED),
                evaluation(3, FEEDBACK_LATENCY_MAX_MS + 1, "rejected", MinerReason.PATCH_REJECTED),
                evaluation(4, 0, "failed", RoundReason.VALIDATOR_ERROR),
                evaluation(5, 1.5, "passed", MinerReason.CHECK_FAILED),  # a stray code on a pass
                evaluation(6, -1, "failed", "check_failed"),  # a raw string is not a code
                evaluation(7, True, "failed", None),
            ],
        )
    )
    verdicts = {
        item.uid: (item.passed, item.response_latency_ms, item.reason_code)
        for item in client.request.verdicts
    }
    assert verdicts == {
        1: (True, 1_234, None),
        2: (False, 5, MinerReason.CHECK_FAILED),
        3: (False, None, MinerReason.PATCH_REJECTED),
        4: (False, 0, None),
        5: (True, None, None),
        6: (False, None, None),
        7: (False, None, None),
    }


def test_round_directories_are_absolute_even_from_a_relative_work_dir(tmp_path, monkeypatch):
    """Before Python 3.12, tempfile keeps a relative dir relative, and the sandbox
    refuses to mount a relative path. The round makes its directories absolute first."""
    import tempfile

    monkeypatch.chdir(tmp_path)
    leased = LeaseResponse(**lease(expires_at=2**53 - 1))
    seen = {}
    real = tempfile.TemporaryDirectory

    def recording(*args, **kwargs):
        if kwargs.get("prefix") != "hone-v3-round-":
            return real(*args, **kwargs)
        seen["dir"] = Path(kwargs["dir"])
        raise RuntimeError("stop after the directories are set up")

    monkeypatch.setattr("rlvr.v3.round.tempfile.TemporaryDirectory", recording)

    async def handler(request):
        if request.url.path == "/v3/challenges/lease":
            return httpx.Response(200, content=leased.model_dump_json())
        return httpx.Response(404)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = V3ProblemServerClient("https://problems.invalid", "validator", http, retries=1)
            return await evaluate_round(
                client, http, [],
                dataclasses.replace(policy(tmp_path), commit_quorum=leased.commit_min_signed_responses),
                cache_dir="rel-cache", work_dir="rel-work",
                candidates=[(slot.submission.uid, slot.submission.hotkey) for slot in leased.slot_pool],
            )

    result = asyncio.run(go())
    assert result.status == "abandoned", result.reason
    assert seen, (result.reason, result.reason_code, result.stage)
    assert seen["dir"].is_absolute() and seen["dir"] == tmp_path / "rel-work"
    assert (tmp_path / "rel-cache").is_dir() and (tmp_path / "rel-work").is_dir()


def test_identical_submissions_are_graded_once_and_every_sender_is_credited(tmp_path, monkeypatch):
    workspace_tar = make_tar([("repo", "dir", b"", 0o755), ("repo/a.txt", "file", b"a", 0o644)])
    workspace_blob = compress(workspace_tar)
    manifest = {
        "manifest_version": 1, "task_type": "repository_patch_v1", "setup": None,
        "checks": [{
            "check_id": "check", "kind": "inspection", "argv": ["/usr/bin/true"], "timeout_s": 1,
            "max_stdout_bytes": 100, "max_stderr_bytes": 100,
            "expect": {"exit_code": 0, "stdout": "gold/out", "stderr": None},
        }],
    }
    verifier_tar = make_tar([
        ("manifest.json", "file", json.dumps(manifest).encode(), 0o644),
        ("checks", "dir", b"", 0o755), ("gold", "dir", b"", 0o755), ("gold/out", "file", b"", 0o644),
    ])
    verifier_blob = compress(verifier_tar)
    contents = {1: b"pass", 2: b"pass", 3: b"fail", 4: b"pass"}  # 1, 2 and 4 sent the same bytes
    workspace_ref = artifact_ref("workspace", workspace_tar, workspace_blob)
    verifier_ref = artifact_ref("verifier", verifier_tar, verifier_blob)
    task_identity = lease()["identity"].model_copy(
        update={"workspace_sha256": workspace_ref.sha256, "verifier_sha256": verifier_ref.sha256}
    )
    task_id = compute_task_id(task_identity)
    slots = []
    for uid in contents:
        current = slot_set(uid=uid, hotkey=f"hk-{uid}", prefix=f"u{uid}")
        slots.append(current.model_validate({
            "submission": current.submission.model_dump() | {"task_id": task_id},
            "trajectory": current.trajectory.model_dump() | {"task_id": task_id},
        }))
    leased = LeaseResponse(**lease(
        identity=task_identity, task_id=task_id, slot_pool=slots, commit_min_signed_responses=3,
        workspace=workspace_ref, verifier=verifier_ref, expires_at=2**53 - 1,
    ))
    downloads, feedback_requests, signed_rounds = [], [], []
    monkeypatch.setattr(protocol, "_HAVE_CRYPTO", False)  # an opaque test identity signs the ledger round
    ledger = RoundLedger("validator", tmp_path / "outbox")

    async def handler(request):
        path = request.url.path
        if request.method == "POST" and path == "/v3/challenges/round":
            signed_rounds.append(SignedRound.model_validate_json(await request.aread()))
            return httpx.Response(200, content=b"{}")
        if request.method == "POST" and path == "/v3/challenges/lease":
            return httpx.Response(200, content=leased.model_dump_json())
        if request.method == "POST" and path == "/v3/challenges/commit":
            response = CommitRevealResponse(
                protocol_version=3, challenge_id=leased.challenge_id, task_id=leased.task_id,
                verifier=verifier_ref, verifier_policy="command-gold-digest-v1",
                verifier_url="https://uploads.invalid/verifier", grading_expires_at=2**53 - 1,
                submission_grants=[{
                    "uid": uid, "hotkey": f"hk-{uid}", "upload_id": f"u{uid}-submission",
                    "sha256": hashlib.sha256(contents[uid]).hexdigest(), "size_bytes": len(contents[uid]),
                    "format": "unified_diff_v1", "read_url": f"https://uploads.invalid/submission-{uid}",
                } for uid in contents],
                artifact_failures=[],
            )
            return httpx.Response(200, content=response.model_dump_json())
        if request.method == "POST" and path == "/v3/challenges/feedback":
            # the signed round is kept (or already delivered) before feedback goes out
            assert signed_rounds or ledger.pending()
            feedback_requests.append(ChallengeFeedbackRequest.model_validate_json(await request.aread()))
            return httpx.Response(200, content=ChallengeFeedbackResponse(
                protocol_version=3, challenge_id=leased.challenge_id, task_id=leased.task_id,
            ).model_dump_json())
        if path == "/workspace":
            return streamed(workspace_blob)
        if path == "/verifier":
            return streamed(verifier_blob)
        if path.startswith("/submission-"):
            downloads.append(path)
            return streamed(contents[int(path.rsplit("-", 1)[1])])
        return httpx.Response(404)

    graded, copies = [], []

    class TimedSolver(Solver):
        def __init__(self, uid, hotkey, content):
            super().__init__(uid, hotkey, content)
            self.latency_ms = 100 * uid

    def fake_grade(workspace, patch, *_args, **_kwargs):
        graded.append(patch)
        return EvaluationResult("passed" if patch == b"pass" else "failed", "" if patch == b"pass" else "no", (), None)

    from rlvr.v3.workspace import materialize_workspace as real_materialize

    def counting_materialize(cached, destination):
        copies.append(destination.name)
        return real_materialize(cached, destination)

    monkeypatch.setattr("rlvr.v3.round.evaluate_repository", fake_grade)
    monkeypatch.setattr("rlvr.v3.round.materialize_workspace", counting_materialize)

    async def go(cleanup=None):
        if cleanup is not None:
            monkeypatch.setattr("rlvr.v3.round._remove_tree", cleanup)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = V3ProblemServerClient("https://problems.invalid", "validator", http, retries=1)
            outcome = await evaluate_round(
                client, http, [TimedSolver(uid, f"hk-{uid}", contents[uid]) for uid in contents],
                dataclasses.replace(policy(tmp_path), grading_concurrency=2, commit_quorum=3),
                cache_dir=tmp_path / "cache", work_dir=tmp_path / "work",
                candidates=[(uid, f"hk-{uid}") for uid in contents],
                ledger=ledger,
            )
            await ledger.retry_pending(client)  # send what the round kept, as the worker would
            return outcome

    result = asyncio.run(go())
    assert result.status == "completed", result.reason
    # one download, one workspace copy and one grading per distinct submission
    assert sorted(graded) == [b"fail", b"pass"]
    assert sorted(downloads) == ["/submission-1", "/submission-3"]
    assert sorted(copies) == ["miner-1", "miner-3"]
    # every sender is evaluated exactly once, with the verdict for its bytes, its
    # own latency and its own trajectory reference
    assert sorted(item.uid for item in result.evaluations) == [1, 2, 3, 4]
    by_uid = {item.uid: item for item in result.evaluations}
    assert {uid: item.result.status for uid, item in by_uid.items()} == {1: "passed", 2: "passed", 3: "failed", 4: "passed"}
    assert by_uid[1].result == by_uid[2].result == by_uid[4].result
    assert by_uid[1].grading_duration_ms == by_uid[2].grading_duration_ms == by_uid[4].grading_duration_ms
    assert {uid: by_uid[uid].latency_ms for uid in contents} == {1: 100, 2: 200, 3: 300, 4: 400}
    assert all(by_uid[uid].trajectory is not None for uid in contents)
    assert len({by_uid[uid].trajectory.upload_id for uid in contents}) == 4
    # the server hears every miner once, and every copy is paid in full
    assert sorted(item.uid for item in feedback_requests[0].verdicts) == [1, 2, 3, 4]
    assert {item.uid: item.passed for item in feedback_requests[0].verdicts} == {1: True, 2: True, 3: False, 4: True}
    assert {item.uid: item.response_latency_ms for item in feedback_requests[0].verdicts} == {1: 100, 2: 200, 3: 300, 4: 400}
    payments = compute_round_payments(result, speed_half_life_ms=180_000, speed_floor=0.95)
    assert payments[3] == 0.0 and payments[1] == 1.0 and 0.95 < payments[4] < payments[2] < 1.0  # slower copies pay the speed factor
    assert len(list(round_records(result, "validator"))) == 1 + 4  # the round, then one record per miner
    # the signed round went to the ledger route: numbered 1, every pool miner once, by uid,
    # the dedup copies each with their own latency, and it verifies by the validator's address
    (signed,) = signed_rounds
    assert signed.round_seq == 1 and signed.challenge_id == leased.challenge_id and signed.task_id == leased.task_id
    assert [(v.uid, v.passed, v.response_latency_ms) for v in signed.verdicts] == [(1, True, 100), (2, True, 200), (3, False, 300), (4, True, 400)]
    assert verify_round("validator", signed.signature, signed.challenge_id, signed.task_id, 1, signed.verdicts)
    assert ledger.pending() == []  # delivered, so nothing is kept
    # ...and another validator, reading the ledger, admits it and scores on it exactly as we paid
    served = LedgerRound(
        validator_hotkey="validator", challenge_id=signed.challenge_id, task_id=signed.task_id, round_seq=1,
        verdicts=signed.verdicts, recorded_at="2026-10-05T12:00:00Z", signature=signed.signature,
    )
    other = LedgerPool(own_hotkey="other", cap_per_validator=50, window_s=4 * 86_400, speed_half_life_ms=180_000, speed_floor=0.95)
    assert other.ingest(
        LedgerPage(protocol_version=3, rounds=[served], next_cursor=None),
        admitted=lambda hk: hk == "validator", hotkeys=["hk-0", *(f"hk-{uid}" for uid in contents)],
        now=pool_module.parse_recorded_at("2026-10-05T12:00:00Z"),
    ) == (1, 0)
    pooled = other.scores(["hk-0", *(f"hk-{uid}" for uid in contents)], {}, min_samples=1, now=pool_module.parse_recorded_at("2026-10-05T12:00:00Z"))
    assert pooled[1:] == pytest.approx([payments[uid] for uid in contents])  # the same payments this validator computed

    # a cleanup fault after grading a shared submission still records every sender
    def broken_cleanup(path):
        raise OSError("cleanup fixture failure")

    graded.clear()
    result = asyncio.run(go(cleanup=broken_cleanup))
    assert result.status == "abandoned" and result.reason_code is RoundReason.CLEANUP_FAILED
    assert len(signed_rounds) == 1 and ledger.last_seq() == 1  # an abandoned round is never signed
    assert sorted(item.uid for item in result.diagnostic_evaluations) == sorted(
        uid for uid in contents if contents[uid] in graded
    )
    assert {1, 2, 4} <= set(item.uid for item in result.diagnostic_evaluations) or b"pass" not in graded
