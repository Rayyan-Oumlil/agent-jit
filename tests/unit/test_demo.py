import os
import subprocess
import sys
from pathlib import Path

from agent_jit.demo import run_demo


async def test_demo_story(tmp_path: Path) -> None:
    r = await run_demo(tmp_path)
    assert [x.path for x in r.results] == ["plain", "plain", "compiled", "fallback", "fallback"]
    assert r.results[2].inner_llm_calls == 0
    assert r.refunds == {"8821": 1, "7730": 1, "9001": 1, "9002": 1}
    assert "9003" not in r.refunds and "9002" not in r.emails


async def test_demo_numbers_and_answers(tmp_path: Path) -> None:
    r = await run_demo(tmp_path)
    assert r.emails == {"8821": 1, "7730": 1, "9001": 1}
    assert r.results[0].router_tokens == 0 and r.results[0].inner_llm_calls > 0
    assert r.results[2].router_tokens > 0 and r.results[2].inner_tokens == 0
    assert r.results[2].answer == "Refunded 275 for order 9001 and emailed alan@example.com."
    assert r.results[3].answer == "Refund for order 9002 is pending review."
    assert r.results[4].answer == "Order 9003 cannot be refunded (cancelled)."
    assert r.writes_per_run == (2, 2, 2, 1, 0)


async def test_fallback_does_not_redo_work_or_repeat_the_refund(tmp_path: Path) -> None:
    r = await run_demo(tmp_path)
    # run 4: compiled code ran get_order, get_customer, refund; the guard on the refund result
    # failed; the agent only had to react (2 calls: ask again, then answer).
    assert r.results[3].inner_llm_calls == 2
    assert r.repeat_refund_requests == 1
    assert r.refunds["9002"] == 1
    # run 5: the guard on get_order failed; the agent only had to answer.
    assert r.results[4].inner_llm_calls == 1


async def test_generated_skill_drops_the_dead_read_and_keeps_the_checks(tmp_path: Path) -> None:
    await run_demo(tmp_path)
    source = (tmp_path / "skills" / "skill_1.py").read_text()
    assert "search_orders" not in source
    for tool in ("get_order", "get_customer", "refund_order", "send_email"):
        assert tool in source
    assert "'delivered'" in source and "'refunded'" in source


def test_module_runs_with_no_api_key(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if "API_KEY" not in k and "TOKEN" not in k}
    done = subprocess.run(
        [sys.executable, "-m", "agent_jit.demo"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("run ")]
    assert [ln.split()[2] for ln in lines] == ["plain", "plain", "compiled", "fallback", "fallback"]
    assert "async def run(ctx" in done.stdout
    assert not (tmp_path / ".agent_jit").exists()


async def test_demo_report_carries_stats(tmp_path: Path) -> None:
    r = await run_demo(tmp_path)
    assert r.stats is not None
    assert (r.stats.plain, r.stats.compiled, r.stats.fallback) == (2, 1, 2)
    assert r.stats.compile_tokens == 0
