"""Prompt allocation for one on-policy optimizer step at a time."""

from collections import Counter, deque

from build_arms import hash_order, load_verified_clean_pools


def clean_stream():
    train, _, _ = load_verified_clean_pools()
    return train


def total_milestones(targets, offset, budget):
    if any(not offset < t <= offset + budget for t in targets):
        raise ValueError("Total milestones must lie within the training interval")
    return {("tok_%dk" % (t // 1000) if t % 1000 == 0 else f"tok_{t}"): t - offset for t in targets}


class PromptSampler:
    def __init__(self, rows, seed, mode, max_visits, cursor=0, epoch=0, state=None):
        self.source = rows
        self.rows = {r["id"]: r for r in rows}
        self.seed, self.mode, self.max_visits = seed, mode, max_visits
        self.cursor, self.epoch = cursor, epoch
        self.order = self.shuffled()
        state = state or {}
        self.queue = deque(state.get("frontier_queue", []))
        self.attempted = set(state.get("attempted_ids", []))
        self.updated = set(state.get("updated_ids", []))
        self.counts = Counter(state.get("counts", {}))

    def shuffled(self):
        return sorted(self.source, key=lambda row: hash_order(self.seed + 10000 * self.epoch, row["id"]))

    def state(self):
        return dict(
            frontier_queue=list(self.queue),
            attempted_ids=sorted(self.attempted),
            updated_ids=sorted(self.updated),
            counts=dict(self.counts),
        )

    def metrics(self):
        keys = (
            "attempted_groups_total",
            "active_groups_total",
            "discarded_zero_groups",
            "discarded_all_correct_groups",
            "frontier_enqueued_total",
            "frontier_retired_mastered",
            "frontier_retired_max_visits",
        )
        return {
            **{key: self.counts[key] for key in keys},
            "unique_prompts_attempted": len(self.attempted),
            "unique_prompts_updated": len(self.updated),
        }

    def next_fresh(self):
        if self.cursor >= len(self.order):
            if self.mode != "cyclic":
                return None
            self.epoch += 1
            self.cursor = 0
            self.order = self.shuffled()
        row = self.order[self.cursor]
        self.cursor += 1
        return row

    def take(self, n, step):
        picks = []
        while len(picks) < n:
            if self.queue and self.queue[0][2] < step:
                key, visits, _ = self.queue.popleft()
            else:
                row = self.next_fresh()
                if row is None:
                    break
                key, visits = row["id"], 0
            picks.append((key, visits + 1))
        return picks

    def observe(self, key, visit, step, samples):
        k = sum(s["correct"] for s in samples)
        mixed = 0 < k < len(samples)
        self.attempted.add(key)
        self.counts["attempted_groups_total"] += 1
        category = (
            "active_groups_total"
            if mixed
            else ("discarded_zero_groups" if k == 0 else "discarded_all_correct_groups")
        )
        self.counts[category] += 1
        if self.mode == "frontier_buffer" and (mixed or visit > 1):
            if k == len(samples):
                self.counts["frontier_retired_mastered"] += 1
            elif visit >= self.max_visits:
                self.counts["frontier_retired_max_visits"] += 1
            else:
                self.queue.append((key, visit, step))
                self.counts["frontier_enqueued_total"] += 1
        return mixed

    def collect(self, rollout, step, budget, g, cap, batch, target, on_refill=None):
        initial_budget = budget
        attempted, active = [], []
        while True:
            needed = min((target - len(active)) if target else batch, budget // (g * cap))
            if needed == 0 or (self.mode == "streaming_random" and needed < batch):
                break
            if self.mode == "streaming_random" and len(self.order) - self.cursor < batch:
                break
            picks = self.take(needed, step)
            if not picks:
                break
            groups = rollout([self.rows[key] for key, _ in picks], len(attempted))
            for (key, visit), group in zip(picks, groups, strict=True):
                samples = group["samples"]
                if group["id"] != key or len(samples) != g:
                    raise ValueError("Rollout does not match requested prompt group")
                for sample in samples:
                    if not 0 < sample["generated"] <= sample["physical_tokens"] <= cap:
                        raise ValueError("Invalid rollout token count")
                    budget -= sample["physical_tokens"]
                group["visit"] = visit
                if self.observe(key, visit, step, samples):
                    active.append(group)
                attempted.append(group)
            if not target:
                break
            if len(active) < target and on_refill:
                on_refill(initial_budget - budget)
        if target:
            update = active if len(active) == target else []
        else:
            update = attempted
        return attempted, update
