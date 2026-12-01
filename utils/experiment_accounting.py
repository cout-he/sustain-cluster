from collections import Counter


def classify_tasks(released, *, cutoff, finished=(), running=(), queued=(), in_transit=(), unassigned=()):
    """Give each released task one outcome, in release order, at the settlement cutoff."""
    released_ids = {id(task) for task in released}
    if len(released_ids) != len(released):
        raise ValueError("The same task was released more than once")
    states = {}

    for label, tasks in (
        ("finished", finished), ("running", running), ("queued", queued),
        ("in_transit", in_transit), ("unassigned", unassigned),
    ):
        for task in tasks:
            task_id = id(task)
            if task_id not in released_ids:
                raise ValueError("A task in the terminal ledger was never released")
            if task_id in states:
                raise ValueError("A released task has multiple terminal states")

            # The simulator frees a task's resources at the next step boundary.
            # Work ending by the cutoff counts even when there is no next step.
            state = label
            if label in ("finished", "running") and task.finish_time <= cutoff:
                state = "completed_on_time" if task.finish_time <= task.sla_deadline else "completed_late"
            elif label == "finished":
                raise ValueError("A task recorded as finished ends past the settlement cutoff")
            states[task_id] = state

    missing = len(released_ids - states.keys())
    if missing:
        raise ValueError(f"{missing} released task(s) have no terminal state")
    return [states[id(task)] for task in released]


def summarize_tasks(states):
    """Use all released tasks as the denominator for completion and SLA rates."""
    counts = Counter(states)
    released = len(states)
    completed = counts["completed_on_time"] + counts["completed_late"]
    sla_not_met = released - counts["completed_on_time"]
    return {
        "released": released,
        "completed": completed,
        "completed_on_time": counts["completed_on_time"],
        "completed_late": counts["completed_late"],
        "unfinished": released - completed,
        "running": counts["running"],
        "queued": counts["queued"],
        "in_transit": counts["in_transit"],
        "unassigned": counts["unassigned"],
        "completion_rate": completed / released if released else None,
        "sla_not_met": sla_not_met,
        "sla_not_met_rate": sla_not_met / released if released else None,
    }
