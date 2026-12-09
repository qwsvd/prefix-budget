"""Version-pinned vLLM 0.34.0 scheduler experiment."""

import hashlib
import inspect
import os
import textwrap
from pathlib import Path

from vllm.v1.core.sched import scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from .prefill_budget import StepPrefillBudget

SCHEDULER_SHA256 = "8f5bd5d0a4ee344d23466fdb842716042673f6c9a081d5c80bae565a9d514b41"


def instrument(source):
    """Inject accounting where upstream computes and commits token budgets."""
    edits = (
        (
            "    self.current_step += 1\n",
            """    self.current_step += 1
    step_budget = StepPrefillBudget(
        self.prefill_limit, self.running, self.waiting, self.kv_holding_waiting
    )
""",
        ),
        (
            """        # Apply Mamba alignment before encoder caps.
""",
            """        num_new_tokens = step_budget.cap(request, num_new_tokens)
        # Apply Mamba alignment before encoder caps.
""",
        ),
        (
            "                        token_budget += restored\n",
            (
                "                        step_budget.refund(preempted_req_id)\n"
                "                        token_budget += restored\n"
            ),
        ),
        (
            """        req_to_new_blocks[request_id] = new_blocks
        num_scheduled_tokens[request_id] = num_new_tokens
""",
            """        req_to_new_blocks[request_id] = new_blocks
        step_budget.charge(request, num_new_tokens)
        num_scheduled_tokens[request_id] = num_new_tokens
""",
        ),
        (
            "                request_token_budget = min(token_budget, input_budget - draft_slots)\n",
            """                request_token_budget = min(token_budget, input_budget - draft_slots)
                request_token_budget = step_budget.cap(
                    request, request_token_budget, num_computed_tokens
                )
                if request_token_budget <= 0:
                    skip_request(request_queue)
                    continue
""",
        ),
        (
            """            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
""",
            """            step_budget.charge(request, num_new_tokens, num_computed_tokens)
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
""",
        ),
        (
            "    return scheduler_output\n",
            """    if step_budget.active:
        self.budget_steps += 1
        self.max_capped_prefill = max(
            self.max_capped_prefill, self.prefill_limit - step_budget.remaining
        )
        if self.budget_steps == 1 or self.budget_steps % 256 == 0:
            budget_logger.info(
                "Prefill budget: active_steps=%d max_ordinary_prefill=%d limit=%d",
                self.budget_steps, self.max_capped_prefill, self.prefill_limit,
            )
    return scheduler_output
""",
        ),
    )
    for before, after in edits:
        # Match entire lines so a deeper indentation cannot hit a shallower site.
        start = "\n" + before
        if source.count(start) != 1:
            raise RuntimeError(
                f"Unexpected schedule anchor {before.strip().splitlines()[0]}"
            )
        source = source.replace(start, "\n" + after, 1)
    return source


def build_schedule():
    path = Path(inspect.getfile(scheduler.Scheduler))
    if hashlib.sha256(path.read_bytes()).hexdigest() != SCHEDULER_SHA256:
        raise RuntimeError(
            "The installed vLLM scheduler differs from the audited source"
        )
    source = textwrap.dedent(inspect.getsource(scheduler.Scheduler.schedule))
    namespace = {
        **vars(scheduler),
        "StepPrefillBudget": StepPrefillBudget,
        "budget_logger": scheduler.logger,
    }
    # Compile only the installed source identified by the hash above.
    exec(compile(instrument(source), str(path) + ":prefill-budget", "exec"), namespace)  # noqa: S102
    return namespace["schedule"]


class ReservedAsyncScheduler(AsyncScheduler):
    """Use the upstream async scheduler with a patched token budget."""

    schedule = build_schedule()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prefill_limit = int(os.environ.get("PREFIX_ORDINARY_PREFILL_LIMIT", "0"))
        if self.prefill_limit < 0:
            raise ValueError("The ordinary prefill limit must be nonnegative")
        self.budget_steps = 0
        self.max_capped_prefill = 0
        scheduler.logger.info(
            "Ordinary aggregate prefill limit: %d", self.prefill_limit
        )
