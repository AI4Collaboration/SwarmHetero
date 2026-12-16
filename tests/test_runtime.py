"""Offline launch, token budget and crash recovery regressions."""

import asyncio
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run
from swarm_diversity import execution
from swarm_diversity.client import (
    BudgetExceededError, FatalAuthError, LLMResponse, OpenRouterClient, RequestRejectedError, _AdaptiveLimiter,
)
from swarm_diversity.config import CONDITIONS_BY_ID
from swarm_diversity.plan import Study, consolidate, plan, studies
from swarm_diversity.progress import RunJournal
from swarm_diversity.swarm import (
    OpenEndedAdapter, candidate_env, iter_jsonl_records,
    render_shared_board, run_swarm, write_deterministic_gz,
)


def response(model):
    return LLMResponse(model, model, "```python\nx = 1\n```\nshort note", "not for disk",
                       "stop", 10, 5, 1, 0.001, 0.1, "mock")


def adapter():
    def evaluate(task, code, sealed):
        return True, 1.0, float(sealed), 0.0, ""
    return OpenEndedAdapter("synthetic", "toy", "toy", "task", "system", "x", evaluate)


class RuntimeTests(unittest.TestCase):
    def test_preview_and_resume_without_site_packages(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            cmd = [sys.executable, "-S", "scripts/run.py", "--benchmark", "adrs", "--tasks",
                   "adrs_cloudcast", "--conditions", "V3_N3_K3_DKG", "--out-dir", tmp]
            initial = subprocess.check_output(cmd, cwd=repo, text=True)
            self.assertIn("12 calls, 0 checkpointed slots", initial)
            journal = RunJournal(directory, "adrs_cloudcast", CONDITIONS_BY_ID["V3_N3_K3_DKG"],
                                 run.protocol_id(None, 0))
            journal.reply(1, 0, response("deepseek"))
            self.assertIn("11 calls, 1 checkpointed slots", subprocess.check_output(cmd, cwd=repo, text=True))
            steps = [dict(agent_idx=i % 3, round_idx=i // 3 + 1, finish_reason="stop") for i in range(12)]
            write_deterministic_gz(directory / "runs.jsonl.gz", [
                dict(condition_id="V3_N3_K3_DKG", task_name="adrs_cloudcast", steps=steps)
            ])
            self.assertIn("0 pending runs", subprocess.check_output(cmd, cwd=repo, text=True))

    def test_previews_never_construct_clients_or_prepare_data(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(execution, "OpenRouterClient") as client, \
                patch("swarm_diversity.benchmarks.algotune.build_or_load_dataset_cache") as build, \
                redirect_stdout(io.StringIO()) as stream:
            run.dispatch(run.parse_args(["--benchmark", "algotune", "--dry-run", "--tasks", "set_cover",
                                         "--suite", "smoke", "--out-dir", tmp]))
            for preset in ("decomp", "decomp_full", "screen", "controls_prompt", "controls_decode", "combined", "focus", "three_axis", "communication"):
                run.dispatch(run.parse_args(["--preset", preset, "--results-dir", tmp]))
            self.assertFalse(list(Path(tmp).iterdir()))
            build.assert_not_called()
            client.assert_not_called()
            for count in ("24", "5,760", "10,368", "11,520", "6,912", "3,456", "28,800", "43,776", "9,216"):
                self.assertIn(f"| {count} LLM calls", stream.getvalue())

    def test_stages_are_strict_supersets_with_identical_assignments(self):
        def slots(preset):
            return {(s.name, task, s.condition(task, cid))
                    for s in studies(preset, run.PRIMARY_FOCUSED_BENCHMARKS) for task in s.tasks for cid in s.conditions}
        self.assertTrue(slots("screen") < slots("focus") < slots("three_axis"))
        self.assertEqual(slots("screen") | slots("controls_prompt") | slots("controls_decode"), slots("focus"))
        self.assertLess(slots("combined"), slots("three_axis"))
        self.assertLess(slots("communication"), slots("three_axis"))

    def test_interrupted_launch_then_resume_uses_exact_preview(self):
        calls = []
        fake = adapter()
        fake.task_name = "adrs_cloudcast"

        async def send(client, payload, use_stream, t0):
            calls.append(payload["model"])
            await asyncio.sleep(0.002)
            return 200, None, "", "```python\nx = 1\n```", "", "stop", {
                "prompt_tokens": 120, "completion_tokens": 50
            }, "synthetic"

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as stream, \
                patch.dict(os.environ, {"OPENAI_BASE_URL": "http://localhost", "OPENAI_API_KEY": "EMPTY"}), \
                patch.object(OpenRouterClient, "_send_once", send), \
                patch.object(OpenRouterClient, "_cooldown", return_value=0), \
                patch.object(execution.Evaluators, "adapter", new_callable=AsyncMock, return_value=fake):
            common = ["--benchmark", "adrs", "--tasks", "adrs_cloudcast",
                      "--conditions", "V3_N3_K3_DKG", "--out-dir", tmp, "--skip-preflight"]
            with self.assertRaises(BudgetExceededError), patch("sys.stderr", io.StringIO()):
                run.dispatch(run.parse_args([*common, "--execute", "--max-calls", "2"]))
            self.assertEqual(len(calls), 2)
            run.dispatch(run.parse_args([*common, "--dry-run"]))
            self.assertIn("10 calls, 2 checkpointed slots", stream.getvalue())
            run.dispatch(run.parse_args([*common, "--execute", "--max-calls", "10"]))
            self.assertEqual(len(calls), 12)
            self.assertTrue((Path(tmp) / "runs.jsonl.gz").exists())
            with patch.object(execution, "OpenRouterClient") as client:
                run.dispatch(run.parse_args([*common, "--execute", "--max-calls", "10"]))
                client.assert_not_called()

    def test_execution_needs_explicit_scope_and_budget(self):
        with patch("sys.stderr", io.StringIO()):
            for flags in (["--execute"], ["--preset", "focus", "--execute"],
                          ["--execute", "--max-calls", "2"], ["--merge", "--dry-run"],
                          ["--dry-run", "--execute"], ["--max-usd", "nan"]):
                with self.assertRaises(SystemExit):
                    run.parse_args(flags)

    def test_archive_flags_partial_runs_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "out"
            cid = "V3_N3_K3_DKG"
            study = Study("adrs", "smoke", "out", ["a", "b", "c"], [cid])
            steps = [dict(agent_idx=i % 3, round_idx=i // 3 + 1, finish_reason="stop") for i in range(12)]
            a = dict(condition_id=cid, task_name="a", steps=steps)
            b = dict(a, task_name="b", steps=[dict(steps[0], finish_reason="http_error", error="HTTP 401"), *steps[1:]])
            c = dict(a, task_name="c", steps=steps[:2])
            write_deterministic_gz(directory / "runs.jsonl.gz", [b, c])
            rec_dir = directory / ".records"
            rec_dir.mkdir()
            (rec_dir / "a.json").write_text(json.dumps(a))
            p = plan(study, directory, "abc")
            self.assertEqual((p.pending, p.calls, p.flagged), ([("c", cid)], 12, 1))
            self.assertEqual(plan(study, directory, "abc", repair=True).calls, 24)
            self.assertEqual(consolidate(directory, study.task_key), 3)
            (directory / "runs.jsonl").write_text('{"partial":')
            with self.assertRaisesRegex(ValueError, "Invalid record"):
                plan(study, directory, "abc")

    def test_partial_round_is_resumed_without_rebuying_replies(self):
        cid = "V3_N3_K3_DKG"
        condition = CONDITIONS_BY_ID[cid]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            study = Study("adrs", "smoke", "out", ["toy"], [cid])
            journal = RunJournal(directory, "toy", condition, "abc")
            client = AsyncMock()
            client.complete.side_effect = [
                response("deepseek"), response("kimi"), response("glm"),
                response("deepseek"), BudgetExceededError(), response("glm"),
            ]
            with self.assertRaises(BudgetExceededError):
                asyncio.run(run_swarm(client, condition, adapter(), journal=journal))
            p = plan(study, directory, "abc")
            self.assertEqual((p.calls, p.saved), (7, 5))
            self.assertNotIn("not for disk", "".join(f.read_text() for f in journal.path.glob("*.json")))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                plan(study, directory, "wrong")
            client = AsyncMock()
            client.complete.side_effect = lambda model, *args, **kwargs: response(model)
            record = asyncio.run(run_swarm(client, condition, adapter(), journal=journal))
            self.assertEqual(client.complete.await_count, 7)
            self.assertEqual(client.complete.await_args_list[0].args[0], "kimi")
            self.assertEqual((record["total_calls"], record["sealed_score"]), (12, 1.0))
            self.assertEqual(plan(study, directory, "abc").calls, 0)
            journal.finish(record)
            self.assertFalse(plan(study, directory, "abc").pending)
            self.assertEqual(consolidate(directory, "task_name"), 1)
            self.assertFalse(plan(study, directory, "abc").pending)
            self.assertEqual(len(list(iter_jsonl_records(directory / "runs.jsonl.gz"))), 1)

    def test_repeat_rotations_and_no_board_privacy(self):
        study = studies("focus", ["algotune"])[0]
        positions = [study.condition(t, study.conditions[-1]).roster[0] for t in study.tasks[:3]]
        self.assertEqual(len(set(positions)), 3)
        cond = replace(CONDITIONS_BY_ID["V3_I3R16_K3_DKG"], rounds=2)
        client = AsyncMock()
        client.complete.side_effect = lambda model, *args, **kw: replace(
            response(model), content=f"```python\nx = '{model}'\n```"
        )
        asyncio.run(run_swarm(client, cond, adapter()))
        for call in client.complete.await_args_list[3:]:
            self.assertIn(call.args[0], call.args[2])
            for other in set(cond.roster) - {call.args[0]}:
                self.assertNotIn(other, call.args[2])

    def test_shared_board_keeps_all_top_three_distinct_solutions_and_full_notes(self):
        entries = [
            dict(agent_idx=i, round_idx=1,
                 code=f"solution{i}\n" + "\n".join(f"v{i}_{k} = {k}" for k in range(1200)),
                 dev_valid=True, dev_score=3 - i, board_note=f"note{i} " + "x" * 900)
            for i in range(3)
        ]
        board = render_shared_board(entries, adapter(), 3)
        for i in range(3):
            self.assertIn(f"solution{i}", board)
            self.assertIn(f"note{i} " + "x" * 900, board)
        self.assertNotIn("(you)", board)

    def test_worker_env_does_not_inherit_credentials(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "dummy", "MY_SECRET": "dummy", "HTTP_PROXY": "dummy"}):
            self.assertFalse({"OPENAI_API_KEY", "MY_SECRET", "HTTP_PROXY"} & candidate_env().keys())


class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_waiter_passes_on_capacity(self):
        limiter = _AdaptiveLimiter(1)
        await limiter.acquire()
        first = asyncio.create_task(limiter.acquire())
        second = asyncio.create_task(limiter.acquire())
        await asyncio.sleep(0)
        await limiter.release()
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        await asyncio.wait_for(second, timeout=2)
        await limiter.release()
        self.assertEqual(limiter._in_flight, 0)

    async def setup_client(self, handler, **limits):
        client = OpenRouterClient(base_url="http://localhost", api_key="EMPTY", **limits)
        await client.aclose()
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        client._cooldown = lambda *args: 0
        client._disable_stream = True
        return client

    async def test_hard_post_limit_includes_retries(self):
        attempts = []

        def handler(request):
            attempts.append(request)
            return httpx.Response(503)

        client = await self.setup_client(handler, max_calls=2)
        with patch("swarm_diversity.client.asyncio.sleep", new_callable=AsyncMock):
            with self.assertRaises(BudgetExceededError):
                await client.complete("glm", "s", "u")
        self.assertEqual(len(attempts), 2)

    async def test_reserve_prevents_concurrent_overspend_and_does_not_drop_paid_slots(self):
        payloads = []

        async def handler(request):
            payloads.append(json.loads(request.content))
            await asyncio.sleep(0.005)
            return httpx.Response(200, json={"choices": [{"message": {"content": "note"}, "finish_reason": "stop"}]})

        client = await self.setup_client(handler, max_usd=0.0015, max_output_tokens=100, max_concurrency=4)
        results = await asyncio.gather(*(client.complete("kimi", "s", "u") for _ in range(5)), return_exceptions=True)
        self.assertEqual(len(payloads), 1)
        self.assertEqual(payloads[0]["max_tokens"], 100)
        self.assertEqual(sum(isinstance(r, BudgetExceededError) for r in results), 4)
        self.assertTrue(next(r for r in results if isinstance(r, LLMResponse)).usage_estimated)
        self.assertEqual(client._in_progress, 0)

    async def test_stream_and_short_notes_are_not_retried(self):
        def handler(request):
            event = {"choices": [{"delta": {"content": "note", "reasoning": "hidden"}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 850}}
            return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")
        client = await self.setup_client(handler, max_calls=1, keep_reasoning=False)
        client._disable_stream = False
        result = await client.complete("deepseek", "s", "u")
        self.assertEqual((result.content, result.reasoning, client.stats()["reported_tokens"]), ("note", "", 860))
        self.assertIsNone(result.cached_tokens)
        self.assertIsNone(client.stats()["cache_hit_pct"])

    async def test_stream_usage_metadata_is_optional_and_never_buys_an_extra_reply(self):
        details = iter([{"cached_tokens": "n/a"}, {"cached_tokens": 0}, {"prompt_cache_hit_tokens": 80}])

        def handler(request):
            first = {"choices": [{"delta": {"content": "结果", "reasoning": "why"}}]}
            last = {"choices": [{"finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, **next(details)}}
            text = f": keep-alive\ndata: nope\ndata: {json.dumps(first)}\ndata: {json.dumps(last)}\ndata: [DONE]\n"
            return httpx.Response(200, text=text + 'data: {"error": "after done"}\n')

        client = await self.setup_client(handler, max_calls=3)
        client._disable_stream = False
        for cached in (None, 0, 80):
            reply = await client.complete("kimi", "sys", "usr")
            self.assertEqual((reply.content, reply.reasoning, reply.cached_tokens), ("结果", "why", cached))
        stats = client.stats()
        self.assertEqual((stats["attempts"], stats["prompt_tokens"], stats["cache_observed_tokens"]), (3, 300, 200))
        self.assertEqual(stats["cache_hit_pct"], 40.0)

    async def test_auth_and_decoding_rejections_stop(self):
        for status, exception in [(403, FatalAuthError), (400, RequestRejectedError)]:
            client = await self.setup_client(lambda request: httpx.Response(status, text="unknown reasoning"))
            with self.assertRaises(exception):
                await client.complete("deepseek", "s", "u")
            self.assertEqual(client.stats()["attempts"], 1)

    async def test_sse_token_stall_watchdog_aborts_keepalive_hang(self):
        class _StalledStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                for _ in range(5):
                    yield b": keep-alive\n\n"
                    await asyncio.sleep(0.03)

        client = await self.setup_client(lambda request: httpx.Response(200, stream=_StalledStream()), stall_s=0.05)
        client._disable_stream = False
        reply = await client.complete("glm", "s", "u", max_retries=0)
        self.assertEqual(reply.finish_reason, "error")
        self.assertIn("stalled", reply.error)


if __name__ == "__main__":
    unittest.main()
