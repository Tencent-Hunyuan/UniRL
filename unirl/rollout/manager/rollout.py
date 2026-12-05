"""Driver-side rollout manager over per-slot launchers; see :class:`RolloutManager`."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence

from unirl.rollout.manager.buffers import CompleteGroups, PendingGroups, roots_of
from unirl.rollout.manager.dispatch import PoolSnapshot, RolloutPool
from unirl.rollout.manager.filters import RolloutFilter, identity, validate_filter_output

if TYPE_CHECKING:
    from unirl.distributed.group.handle import Handle
    from unirl.types.sample import Sample

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RolloutCounters:
    """Event counts: cumulative in snapshots, differences from drain_metrics; see ../README.md."""

    launched_tasks: int = 0
    completed_tasks: int = 0
    dropped_groups: int = 0
    carried_tasks: int = 0
    finished_tasks: int = 0


@dataclass(frozen=True)
class RolloutSnapshot:
    pool: PoolSnapshot
    ready_groups: int
    pending_roots: int
    oldest_ready_output_version: Optional[int]
    counters: RolloutCounters


class RolloutManager:
    """Driver-side rollout scheduling: bounded dispatch, sibling grouping, root-atomic filtering, published version."""

    def __init__(
        self,
        rollout: "Handle",
        *,
        launchers: Sequence[Callable[["Sample"], Any]],
        capacities: Sequence[int],
        group_size: int,
        filter_fn: RolloutFilter = identity,
        affinity_policy: str = "least_loaded",
        dispatch_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._rollout = rollout
        pool_kwargs = dict(dispatch_kwargs or {})
        pool_kwargs.setdefault("affinity_policy", affinity_policy)
        self._pool = RolloutPool(launchers, capacities, **pool_kwargs)
        self._group_size = int(group_size)
        self._pending = PendingGroups(group_size)
        self._complete = CompleteGroups()
        self._filter = filter_fn
        self._published_version = 0
        self._failure: Optional[BaseException] = None
        self._closed = False
        self._dropped_groups_total = 0
        self._carried_tasks_total = 0
        self._finished_tasks_total = 0
        self._metrics_baseline = RolloutCounters()

    def submit(self, tasks: List["Sample"]) -> None:
        self._ensure_open()
        self._pool.add(list(tasks))

    def collect(self, n: int, *, current_version: int) -> List[List["Sample"]]:
        self._ensure_open()
        n = int(n)
        if n <= 0:
            raise ValueError(f"collect count must be positive; got {n}")
        current_version = int(current_version)
        if current_version < 0:
            raise ValueError(f"current_version must be non-negative; got {current_version}")

        try:
            while True:
                self._route(self._resolve(self._pool.take_completed(block=False)), allow_suspended=False)
                self._filter_complete(current_version)
                selected = self._complete.take(n)
                if selected is not None:
                    return selected
                if not self._pool.live:
                    raise RuntimeError(f"needed {n} rollout groups, collected {self._complete.group_count}")
                self._route(self._resolve(self._pool.take_completed(block=True)), allow_suspended=False)
        except BaseException as exc:
            self._poison(exc)
            raise

    def quiesce(self, *, current_version: int) -> List["Sample"]:
        self._ensure_open()
        current_version = int(current_version)
        if current_version < 0:
            raise ValueError(f"current_version must be non-negative; got {current_version}")
        try:
            undispatched = self._pool.pause()
            self._rollout.set_stopping(True)
            completed = self._resolve(self._pool.drain())
            self._rollout.set_stopping(False)

            suspended = self._route(completed, allow_suspended=True)
            self._filter_complete(current_version)
            candidates = [*undispatched, *suspended]
            tails_by_root: Dict[str, List["Sample"]] = defaultdict(list)
            carried = []
            for sample in candidates:
                roots = roots_of(sample)
                if len(roots) == 1:
                    tails_by_root[roots[0]].append(sample)
                elif self._keep_root([sample], current_version=current_version):
                    carried.append(sample)

            for root, tails in tails_by_root.items():
                known = [*self._pending.get(root), *tails]
                if self._keep_root(known, current_version=current_version):
                    carried.extend(tails)
                else:
                    discarded = self._pending.discard(root)
                    logger.info(
                        "rollout filter discarded incomplete root=%s tails=%d completed=%d",
                        root,
                        len(tails),
                        discarded,
                    )
            self._carried_tasks_total += len(carried)
            return carried
        except BaseException as exc:
            self._poison(exc)
            raise

    def finish(self, tasks: List["Sample"], *, current_version: int) -> None:
        """Run an isolated carried prefix to terminal completion without admitting other work."""
        self._ensure_open()
        if current_version < 0:
            raise ValueError(f"current_version must be non-negative; got {current_version}")
        if not tasks:
            return
        try:
            completed = self._resolve(self._pool.run_to_completion(list(tasks)))
            self._route(completed, allow_suspended=False)
            self._filter_complete(current_version)
            self._finished_tasks_total += len(tasks)
        except BaseException as exc:
            self._poison(exc)
            raise

    def sync_weights(self, weight_sync: object, *, output_version: int) -> int:
        self._ensure_open()
        next_version = int(output_version)
        if next_version < self._published_version:
            raise ValueError(
                f"output_version must be monotonic; current={self._published_version}, next={next_version}"
            )
        try:
            self._route(self._resolve(self._pool.take_completed(block=False)), allow_suspended=False)
            if self._pool.live:
                raise RuntimeError("sync_weights requires no queued or in-flight rollout work")
            weight_sync.sync()
            self._rollout.set_version(next_version)
            self._published_version = next_version
            return self._published_version
        except BaseException as exc:
            self._poison(exc)
            raise

    @property
    def published_version(self) -> int:
        return self._published_version

    @property
    def counts(self) -> tuple[int, int]:
        self._raise_if_failed()
        inflight_count, completed_count = self._pool.counts
        return inflight_count, completed_count + self._complete.group_count

    def dispatch_stats(self, *, reset: bool = False) -> Dict[str, float]:
        """Return rollout-pool sibling dispersion and co-location statistics."""
        self._raise_if_failed()
        return self._pool.dispatch_stats(reset=reset)

    def snapshot(self) -> RolloutSnapshot:
        """Read local state between driver operations without consuming counters; see ../README.md."""
        self._ensure_open()
        pool = self._pool.snapshot()
        return RolloutSnapshot(
            pool=pool,
            ready_groups=self._complete.group_count,
            pending_roots=len(self._pending),
            oldest_ready_output_version=self._complete.oldest_output_version,
            counters=RolloutCounters(
                launched_tasks=pool.launched_tasks_total,
                completed_tasks=pool.completed_tasks_total,
                dropped_groups=self._dropped_groups_total,
                carried_tasks=self._carried_tasks_total,
                finished_tasks=self._finished_tasks_total,
            ),
        )

    def drain_metrics(self) -> tuple[RolloutSnapshot, RolloutCounters]:
        """Read a snapshot and advance the single driver's delta baseline; see ../README.md."""
        snapshot = self.snapshot()
        delta = RolloutCounters(
            **{
                field.name: getattr(snapshot.counters, field.name) - getattr(self._metrics_baseline, field.name)
                for field in fields(RolloutCounters)
            }
        )
        self._metrics_baseline = snapshot.counters
        return snapshot, delta

    @property
    def empty(self) -> bool:
        self._raise_if_failed()
        return not self._pool.live and not self._complete and not self._pending

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._failure is None and self._pool.live:
                self.quiesce(current_version=self._published_version)
        except BaseException:
            # Teardown path: log instead of re-raising so close() cannot mask the primary error.
            logger.exception("RolloutManager.close: discarding in-flight rollout work after a failure")
        finally:
            self._pool.close()
            self._closed = True

    def _resolve(self, units: List[Any]) -> List[tuple[int, "Sample"]]:
        return [(unit.sequence, unit.pending.result()) for unit in units]

    def _route(self, results: List[tuple[int, "Sample"]], *, allow_suspended: bool) -> List["Sample"]:
        terminal_trajectories = []
        suspended = []
        for _, sample in results:
            status = sample.parts[-1].harness_status if sample.parts else None
            if status == "suspended":
                if not allow_suspended:
                    raise RuntimeError("trajectory suspended outside quiesce")
                suspended.append(sample)
            elif status is None:
                self._complete.add(self._batch_group_count(sample), [sample])
            else:
                self._require_stamped_generated_parts(sample)
                terminal_trajectories.append(sample)
        for group in self._pending.add(terminal_trajectories):
            self._complete.add(1, group)
        return suspended

    def _batch_group_count(self, sample: "Sample") -> int:
        roots = roots_of(sample)
        if not sample.gen_parts():
            raise RuntimeError("completed batch rollout has no generated Parts")
        self._require_stamped_generated_parts(sample)
        descendants = Counter(sample.root_group_ids(-1))
        malformed = {root: descendants.get(root, 0) for root in roots if descendants.get(root, 0) != self._group_size}
        extra = set(descendants) - set(roots)
        if malformed or extra:
            raise RuntimeError(
                f"batch rollout fan-out does not match group_size={self._group_size}: "
                f"malformed={malformed}, extra_roots={sorted(extra)}"
            )
        return len(roots)

    def _filter_complete(self, current_version: int) -> None:
        before = self._complete.group_count
        self._complete.filter(lambda samples: self._apply_filter(samples, current_version=current_version))
        dropped = before - self._complete.group_count
        self._dropped_groups_total += dropped
        if dropped:
            logger.warning(
                "rollout filter dropped %d/%d buffered rollout group(s) at version %d",
                dropped,
                before,
                current_version,
            )

    def _apply_filter(self, samples: List["Sample"], *, current_version: int) -> List["Sample"]:
        candidates = list(samples)
        kept = list(self._filter(list(candidates), current_version))
        validate_filter_output(candidates, kept)
        return kept

    def _keep_root(self, samples: List["Sample"], *, current_version: int) -> bool:
        candidates = list(samples)
        kept = self._apply_filter(candidates, current_version=current_version)
        if kept and Counter(map(id, kept)) != Counter(map(id, candidates)):
            raise RuntimeError("rollout filter must retain or discard an entire incomplete root")
        return bool(kept)

    @staticmethod
    def _require_stamped_generated_parts(sample: "Sample") -> None:
        unstamped = [index for index, part in enumerate(sample.gen_parts()) if part.output_version is None]
        if unstamped:
            raise RuntimeError(f"completed rollout has unstamped generated Parts at indices {unstamped}")

    def _poison(self, exc: BaseException) -> None:
        # Completed work may have been lost mid-route; the manager must not report clean state after.
        if self._failure is None:
            self._failure = exc

    def _raise_if_failed(self) -> None:
        if self._failure is not None:
            raise RuntimeError("RolloutManager is unusable after an earlier failure") from self._failure

    def _ensure_open(self) -> None:
        self._raise_if_failed()
        if self._closed:
            raise RuntimeError("RolloutManager is closed")


__all__ = ["RolloutCounters", "RolloutManager", "RolloutSnapshot"]
