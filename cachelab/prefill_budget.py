"""Track the aggregate ordinary-priority prefill budget for one scheduler step."""

from itertools import chain


class StepPrefillBudget:
    def __init__(self, limit, running, waiting, holding):
        self.active = limit > 0 and any(
            request.priority < 0 for request in chain(running, waiting, holding)
        )
        self.remaining = limit
        self.spent = {}

    def cap(self, request, token_budget, computed=None):
        if computed is None:
            computed = request.num_computed_tokens
        if (
            self.active
            and request.priority >= 0
            and computed < request.num_prompt_tokens
        ):
            return min(token_budget, self.remaining)
        return token_budget

    def charge(self, request, tokens, computed=None):
        if computed is None:
            computed = request.num_computed_tokens
        if (
            not self.active
            or request.priority < 0
            or computed >= request.num_prompt_tokens
        ):
            return
        spent = min(tokens, request.num_prompt_tokens - computed)
        if spent > self.remaining:
            raise RuntimeError("Ordinary prefill exceeded the step budget")
        self.spent[request.request_id] = spent
        self.remaining -= spent

    def refund(self, request_id):
        self.remaining += self.spent.pop(request_id, 0)
