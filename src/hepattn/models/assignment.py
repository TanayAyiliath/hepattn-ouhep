"""Direct query-to-object assignment for dynamic queries.

Every dynamic query starts from one constituent (its seed), and in training the object that made this constituent is known.
So the target of a query is known before any matching: no cost matrix is needed, and the target cannot change because the
predicted masks changed.
"""

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor


def assign_by_seed(
    seed_idx: Tensor,
    seed_prob: Tensor,
    query_valid: Tensor,
    object_valid: Tensor,
    object_constituent: Tensor,
) -> tuple[Tensor, Tensor]:
    """Give each object the most confident query that was seeded by one of its own constituents.

    Args:
        seed_idx: (N_queries,) index of each query's seed among the constituents. Ignored where query_valid is False.
        seed_prob: (N_queries,) predicted seed probability, used to choose between several queries on one object.
        query_valid: (N_queries,) bool, False for padding.
        object_valid: (N_objects,) bool.
        object_constituent: (N_objects, N_constituents) bool truth masks.

    Returns:
        - object_query: (N_objects,) index of the query assigned to each object, -1 if the object has no seed.
        - query_on_object: (N_queries,) bool, True if the seed lies on a valid object. Those that are not in object_query
          are duplicates.
    """
    on_object = object_constituent[:, seed_idx.clamp_min(0)].bool() & object_valid.unsqueeze(-1) & query_valid.unsqueeze(0)
    query_on_object = on_object.any(0)

    # A constituent can be shared. Its query then goes to the first object only, so that no query is used twice.
    on_object &= on_object.cumsum(0, dtype=torch.int16) == 1

    score = torch.where(on_object, seed_prob.unsqueeze(0), -1.0)
    best_score, object_query = score.max(-1)
    return torch.where(best_score >= 0, object_query, -1), query_on_object


def complete_assignment(object_query: Tensor, object_valid: Tensor, query_valid: Tensor, cost: Tensor) -> Tensor:
    """Match the valid objects without a seed to the unused valid queries, leaving the seeded pairs as they are.

    Args:
        object_query: (N_objects,) output of assign_by_seed.
        object_valid: (N_objects,) bool.
        query_valid: (N_queries,) bool.
        cost: (N_queries, N_objects) matching cost.

    Returns:
        (N_objects,) like object_query. Objects stay at -1 only if there are more of them than unused queries.
    """
    free_query = query_valid.clone()
    free_query[object_query[object_query >= 0]] = False
    queries = torch.where(free_query)[0]
    objects = torch.where(object_valid & (object_query < 0))[0]
    if len(queries) == 0 or len(objects) == 0:
        return object_query

    # scipy and not Matcher: the problem is small and can have more objects than queries, and lap1015 is wrong for 1 to 3 rows
    sub_cost = cost[queries][:, objects].float().nan_to_num(nan=1e6, posinf=1e6, neginf=-1e6)
    query_idx, object_idx = (torch.from_numpy(idx).to(queries.device) for idx in linear_sum_assignment(sub_cost.cpu().numpy()))
    object_query = object_query.clone()
    object_query[objects[object_idx]] = queries[query_idx]
    return object_query


def assignment_to_permutation(object_query: Tensor, num_queries: int) -> Tensor:
    """Extend a partial assignment to a permutation of the queries: perm[i] is the query placed in target slot i.

    Slots without a query get the unused ones in ascending order, as in Matcher.

    Raises:
        ValueError: If the number of target slots and queries differ.
    """
    if len(object_query) != num_queries:
        raise ValueError(f"Seed assignment needs as many target slots as queries, got {len(object_query)} and {num_queries}")
    perm = object_query.clone()
    unused = torch.ones(num_queries, dtype=torch.bool, device=perm.device)
    unused[perm[perm >= 0]] = False
    perm[perm < 0] = torch.where(unused)[0]
    return perm
