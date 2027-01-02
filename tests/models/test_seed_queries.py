"""Seed-centred decoder windows and direct (seed) query assignment."""

import copy
import math

import pytest
import torch
from torch import nn

from hepattn.flex.local_ca import in_centred_window, sliding_window_mask_centred
from hepattn.models.assignment import assign_by_seed, assignment_to_permutation, complete_assignment
from hepattn.models.decoder import MaskFormerDecoder
from hepattn.models.dense import Dense
from hepattn.models.encoder import Encoder
from hepattn.models.input import InputNet
from hepattn.models.maskformer import MaskFormer
from hepattn.models.matcher import SOLVERS, Matcher
from hepattn.models.task import ClassificationTask, IoUPredictionTask, ObjectClassificationTask, ObjectHitMaskTask
from hepattn.utils.sorter import Sorter

DIM = 16
NUM_QUERIES = 12


def brute_force_window(centers, valid, kv_len, window, wrap):
    mask = torch.zeros(len(centers), kv_len, dtype=torch.bool)
    for q, c in enumerate(centers.tolist()):
        if valid[q]:
            for k in range(c - window // 2, c + window // 2 + 1):
                if wrap:
                    mask[q, k % kv_len] = True
                elif 0 <= k < kv_len:
                    mask[q, k] = True
    return mask


@pytest.mark.parametrize("wrap", [True, False])
@pytest.mark.parametrize("window", [2, 8, 40])
def test_centred_window(wrap, window):
    kv_len = 30
    centers = torch.tensor([0, 1, 1, 7, 20, 29, 0])
    valid = torch.tensor([1, 1, 1, 1, 1, 1, 0], dtype=torch.bool)
    expected = brute_force_window(centers, valid, kv_len, window, wrap)

    dense = valid[:, None] & in_centred_window(torch.arange(kv_len)[None], centers[:, None], window, kv_len, wrap)
    assert torch.equal(dense, expected)

    block_mask = sliding_window_mask_centred(window, centers, valid, kv_len, device="cpu", wrap=wrap)
    q, k = torch.meshgrid(torch.arange(len(centers)), torch.arange(kv_len), indexing="ij")
    assert torch.equal(block_mask.mask_mod(0, 0, q, k), expected)


def test_centred_window_odd():
    with pytest.raises(ValueError, match="even"):
        sliding_window_mask_centred(3, torch.zeros(2, dtype=torch.long), torch.ones(2, dtype=torch.bool), 10, device="cpu")


def test_assign_by_seed():
    # Object 0: hits 0-2, object 1: hits 2-4 (hit 2 is shared), object 2: hit 5, object 3: hit 6 but not valid, hit 7: noise
    masks = torch.zeros(6, 8, dtype=torch.bool)
    masks[0, :3] = masks[1, 2:5] = masks[2, 5] = masks[3, 6] = True
    object_valid = torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.bool)
    seed_idx = torch.tensor([0, 1, 2, 6, 7, -1])
    seed_prob = torch.tensor([0.4, 0.9, 0.99, 0.9, 0.9, 0.0])
    query_valid = seed_idx >= 0

    object_query, query_on_object = assign_by_seed(seed_idx, seed_prob, query_valid, object_valid, masks)
    # The shared hit counts for object 0 only. The padded query must not claim hit 0 or the last hit.
    assert object_query.tolist() == [2, -1, -1, -1, -1, -1]
    assert query_on_object.tolist() == [True, True, True, False, False, False]

    perm = assignment_to_permutation(object_query, 6)
    assert perm.tolist() == [2, 0, 1, 3, 4, 5]
    with pytest.raises(ValueError, match="target slots"):
        assignment_to_permutation(object_query, 5)


@pytest.mark.parametrize("num_free", [3, 1])
def test_complete_assignment(num_free):
    """Seeded pairs stay, free queries are matched at minimum cost, padding is never used, and too few queries are handled."""
    object_query = torch.tensor([4, -1, -1, -1, -1, -1])
    object_valid = torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.bool)
    query_valid = torch.zeros(6, dtype=torch.bool)
    query_valid[:num_free] = True
    query_valid[4] = True
    cost = torch.full((6, 6), 5.0)
    cost[0, 2] = 1.0
    cost[2, 1] = 1.0
    cost[4] = -10.0  # would win everything if it were free
    cost[5] = -10.0  # padding
    out = complete_assignment(object_query, object_valid, query_valid, cost)
    assert out.tolist() == ([4, 2, 0, -1, -1, -1] if num_free == 3 else [4, -1, 0, -1, -1, -1])
    assert object_query.tolist() == [4, -1, -1, -1, -1, -1]


def make_model(attn_type="torch", sorter=True, local=True, threshold=0.5, **kwargs):
    decoder_kwargs = {"local_strided_attn": local, "mask_attention": not local, "window_size": 8}
    decoder_kwargs |= {k: kwargs.pop(k) for k in ("window_centring", "window_wrap") if k in kwargs}
    cost = {"mask_dice": 2.0, "mask_focal": 100.0}
    return MaskFormer(
        dim=DIM,
        input_nets=nn.ModuleList([InputNet("hit", net=Dense(3, DIM), fields=["x", "y", "phi"])]),
        sorter=Sorter("phi") if sorter else None,
        input_sort_field=None if sorter else "phi",
        encoder=Encoder(num_layers=1, dim=DIM, attn_type="torch"),
        decoder=MaskFormerDecoder(
            num_queries=NUM_QUERIES,
            num_decoder_layers=2,
            dynamic_queries=True,
            unmask_all_false=not local,
            decoder_layer_config={
                "dim": DIM,
                "attn_kwargs": {"attn_type": attn_type},
                "q_sa_attn_kwargs": {"attn_type": "torch"},
                "bidirectional_ca": False,
            },
            **decoder_kwargs,
        ),
        encoder_tasks=nn.ModuleList([
            ClassificationTask(name="query_init", input_object="hit", classes=["is_first"], net=Dense(DIM, 1), threshold=threshold)
        ]),
        tasks=nn.ModuleList([
            ObjectClassificationTask("track_valid", "query", "track", "particle", {"object_bce": 0.1}, {"object_bce": 0.1}, dim=DIM),
            ObjectHitMaskTask("track_hit_valid", "hit", "query", "track", "particle", losses=cost, costs=cost, dim=DIM),
            IoUPredictionTask("track_iou", "query", "track_hit_valid", "track_hit_logit", "particle_hit", dim=DIM),
        ]),
        matcher=Matcher(default_solver="scipy", adaptive_solver=False),
        **kwargs,
    )


def make_event(num_particles=6, hits_per_particle=5, num_noise=10, seed=0):
    gen = torch.Generator().manual_seed(seed)
    centre = torch.rand(num_particles, generator=gen) * math.tau - math.pi
    phi = (centre[:, None] + 0.1 * torch.randn(num_particles, hits_per_particle, generator=gen)).flatten()
    phi = torch.cat([phi, torch.rand(num_noise, generator=gen) * math.tau - math.pi])
    pid = torch.cat([torch.arange(num_particles).repeat_interleave(hits_per_particle), torch.full((num_noise,), -1)])
    shuffle = torch.randperm(len(phi), generator=gen)
    phi, pid = phi[shuffle], pid[shuffle]
    inputs = {"hit_x": phi.cos(), "hit_y": phi.sin(), "hit_phi": phi, "hit_valid": torch.ones_like(pid, dtype=torch.bool)}
    masks = torch.arange(NUM_QUERIES)[:, None] == pid[None]
    targets = {
        "particle_valid": torch.arange(NUM_QUERIES) < num_particles,
        "particle_hit_valid": masks,
        "hit_valid": inputs["hit_valid"],
        "hit_is_first": masks.int().argmax(1)[:num_particles, None].eq(torch.arange(len(pid))).any(0),
    }
    return {k: v[None] for k, v in inputs.items()}, {k: v[None] for k, v in targets.items()}


class FixedSeeds(nn.Module):
    """Replaces the query_init network: the hits in `seeds` (places in the unsorted input) get their given probability."""

    def __init__(self, task, inputs, seeds):
        super().__init__()
        self.name, self.threshold, self.task = task.name, 0.5, task
        order = inputs["hit_phi"][0].argsort(stable=True)
        prob = torch.zeros(len(order))
        prob[list(seeds)] = torch.tensor(list(seeds.values()))
        self.prob = prob[order][None]

    def forward(self, x):
        return self.task(x)

    def predict(self, outputs):
        return {"hit_is_first_prob": self.prob}

    def loss(self, *args, **kwargs):
        return self.task.loss(*args, **kwargs)


def with_seeds(model, inputs, seeds):
    task = FixedSeeds(model.encoder_tasks[0], inputs, seeds)
    model.encoder_tasks = nn.ModuleList([task])
    model.decoder.encoder_tasks = model.encoder_tasks
    return model


def hits_of(targets, particle):
    return torch.where(targets["particle_hit_valid"][0, particle])[0].tolist()


def test_windows_sit_on_the_seeds():
    """The mask that reaches the decoder layers is centred on the seed's place in the phi-sorted list."""
    inputs, targets = make_event()
    seeds = {hits_of(targets, p)[0]: 0.9 for p in range(6)}
    model = with_seeds(make_model(window_centring="seed"), inputs, seeds)
    seen = []
    model.decoder.decoder_layers[0].register_forward_pre_hook(lambda _m, _a, kw: seen.append(kw["attn_mask"]), with_kwargs=True)
    model(inputs)

    order = inputs["hit_phi"][0].argsort(stable=True)
    place = {hit: i for i, hit in enumerate(order.tolist())}
    centers = torch.tensor(sorted(place[h] for h in seeds) + [0] * (NUM_QUERIES - 6))
    valid = torch.arange(NUM_QUERIES) < 6
    assert torch.equal(seen[0][0], brute_force_window(centers, valid, len(order), 8, wrap=True))


def test_seed_key_positions():
    """Seeds count within their input type, windows count in the merged key sequence."""
    decoder = MaskFormerDecoder(3, {"dim": DIM}, 1, mask_attention=False, local_strided_attn=True, dynamic_queries=True, window_centring="seed")
    decoder.dynamic_query_source = "strip"
    seed_idx = torch.tensor([0, 2, -1])
    is_strip = torch.tensor([[0, 1, 0, 1, 1]], dtype=torch.bool)
    assert decoder.seed_key_positions({"key_is_strip": is_strip}, ["pixel", "strip"], seed_idx)[:2].tolist() == [1, 4]
    unified = {"pixel_valid": torch.ones(1, 7), "strip_valid": torch.ones(1, 3)}
    assert decoder.seed_key_positions(unified, ["pixel", "strip"], seed_idx)[:2].tolist() == [7, 9]


@pytest.mark.parametrize("compiled", [False, True])
def test_flex_matches_torch(compiled):
    """FlexAttention and torch attention give the same outputs with seed-centred windows, also for events of different size."""
    torch.manual_seed(0)
    ref = make_model("torch", window_centring="seed").eval()
    flex = make_model("flex", window_centring="seed").eval()
    flex.load_state_dict(ref.state_dict())
    if compiled:
        flex.decoder.compile(dynamic=True, backend="aot_eager")  # inductor has no CPU kernel for this flex call
    for i, num_noise in enumerate([10, 25, 170]):
        inputs, targets = make_event(num_noise=num_noise, seed=i)
        seeds = {hits_of(targets, p)[i]: 0.9 for p in range(6)}
        outs = []
        for model in (ref, flex):
            task = model.encoder_tasks[0]
            with_seeds(model, inputs, seeds)
            with torch.no_grad():
                outs.append(model(inputs)["final"])
            model.encoder_tasks = nn.ModuleList([task])
        valid = slice(0, 6)
        for task, key in (("track_hit_valid", "track_hit_logit"), ("track_valid", "track_logit")):
            a, b = outs[0][task][key][0, valid], outs[1][task][key][0, valid]
            assert a.isfinite().all()
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("assignment", ["seed", "seed_hungarian"])
def test_seed_loss_targets(assignment):
    """Each query's mask is trained on its own particle, checked through the gradient of the mask logits."""
    inputs, targets = make_event()
    a, b = hits_of(targets, 0), hits_of(targets, 1)
    noise = torch.where(~targets["particle_hit_valid"][0].any(0))[0].tolist()
    # Particle 0 has two seeds, particle 1 one, particles 2-5 none, and there are two false seeds
    seeds = {a[0]: 0.6, a[1]: 0.9, b[2]: 0.7, noise[0]: 0.8, noise[1]: 0.8}
    model = with_seeds(make_model(window_centring="seed", query_assignment=assignment), inputs, seeds).train()
    outputs = model(inputs)
    encoder = outputs["encoder"]
    order = inputs["hit_phi"][0].argsort(stable=True)
    query_of = {order[i].item(): q for q, i in enumerate(encoder["query_seed_idx"][0].tolist()) if i >= 0}
    logits = {name: outputs[name]["track_hit_valid"]["track_hit_logit"] for name in ("layer_0", "layer_1", "final")}
    _, _, losses = model.loss(outputs, targets)

    mask_loss = sum(v for name in logits for v in losses[name]["track_hit_valid"].values())
    for (grad,) in torch.autograd.grad(mask_loss, list(logits.values())):
        pulled_up = grad < 0
        trained = grad.abs().sum(-1) > 0
        for particle, hit in ((0, a[1]), (1, b[2])):
            truth = targets["particle_hit_valid"][0, particle][order]
            assert torch.equal(pulled_up[query_of[hit]], truth)
        others = {query_of[a[0]], query_of[noise[0]], query_of[noise[1]]}
        # "seed": the duplicate and the false seeds get no mask target. "seed_hungarian": they serve particles without a seed.
        for q in others:
            assert trained[q] == (assignment == "seed_hungarian")
        assert not trained[5:].any()  # padding

    assert model.seed_stats["object_seeded_frac"].item() == pytest.approx(2 / 6)
    assert model.seed_stats["query_duplicate_frac"].item() == pytest.approx(1 / 5)
    assert model.seed_stats["query_false_frac"].item() == pytest.approx(2 / 5)


def test_seed_class_targets_and_query_mask():
    """Classification: assigned queries learn 'valid', the other real queries learn 'no object', padding is not trained."""
    inputs, targets = make_event()
    noise = torch.where(~targets["particle_hit_valid"][0].any(0))[0].tolist()
    # Particle 5 is the only one with a seed, so its slot is beyond the number of valid queries
    seeds = {hits_of(targets, 5)[0]: 0.9, noise[0]: 0.8}
    model = with_seeds(make_model(window_centring="seed", query_assignment="seed"), inputs, seeds).train()
    outputs = model(inputs)
    seed_places = outputs["encoder"]["query_seed_idx"][0].tolist()
    order = inputs["hit_phi"][0].argsort(stable=True)
    good = [order[i].item() for i in seed_places[:2]].index(hits_of(targets, 5)[0])
    logit = outputs["final"]["track_valid"]["track_logit"]
    _, _, losses = model.loss(outputs, targets)
    grad = torch.autograd.grad(losses["final"]["track_valid"]["object_bce"], logit)[0][0]
    assert grad[good] < 0
    assert grad[1 - good] > 0
    assert (grad[2:] == 0).all()


def test_eval_uses_matcher():
    """Outside training all assignment modes give the loss of the matcher."""
    inputs, targets = make_event()
    seeds = {hits_of(targets, p)[0]: 0.9 for p in range(4)}
    torch.manual_seed(0)
    base = make_model(window_centring="seed")
    results = []
    for mode in ("hungarian", "seed", "seed_hungarian"):
        model = copy.deepcopy(base)
        model.query_assignment = mode
        model.decoder.output_seeds = mode != "hungarian"
        with_seeds(model, inputs, seeds).eval()
        _, _, losses = model.loss(model(inputs), dict(targets))
        results.append({(a, b, c): v.item() for a, x in losses.items() for b, y in x.items() for c, v in y.items()})
    assert results[0] == results[1] == results[2]
    assert "final_matcher_agreement" in model.seed_stats


def test_no_seeded_object_falls_back_to_matcher():
    inputs, targets = make_event()
    noise = torch.where(~targets["particle_hit_valid"][0].any(0))[0].tolist()
    seeds = dict.fromkeys(noise[:6], 0.9)
    model = with_seeds(make_model(window_centring="seed", query_assignment="seed"), inputs, seeds).train()
    _, _, losses = model.loss(model(inputs), targets)
    assert all(v.isfinite() for layer in losses.values() for task in layer.values() for v in task.values())


def test_invalid_options():
    config = {"dim": DIM}
    with pytest.raises(ValueError, match="dynamic_queries"):
        MaskFormerDecoder(4, config, 1, mask_attention=False, local_strided_attn=True, window_centring="seed")
    with pytest.raises(ValueError, match="local_strided_attn"):
        MaskFormerDecoder(4, config, 1, dynamic_queries=True, window_centring="seed")
    with pytest.raises(ValueError, match="window_centring"):
        MaskFormerDecoder(4, config, 1, window_centring="hit")
    with pytest.raises(ValueError, match="sorted keys"):
        make_model(sorter=False, window_centring="seed")
    with pytest.raises(ValueError, match="query_assignment"):
        make_model(query_assignment="greedy")


def solvers():
    return [name for name in SOLVERS if name in {"scipy", "lap1015_late"}]


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("num_valid", [60, 50, 49, 20])
def test_relative_padding_cost(solver, num_valid):
    """With fewer valid queries than targets every valid query still gets its own target."""
    num_queries, num_targets = 80, 50
    gen = torch.Generator().manual_seed(0)
    cost = 1 + 3 * torch.rand(1, num_queries, num_queries, generator=gen)
    own_target = torch.randperm(num_targets, generator=gen)[:num_valid]
    cost[0, torch.arange(len(own_target)), own_target] = 0.05
    target_valid = torch.arange(num_queries)[None] < num_targets
    query_valid = torch.arange(num_queries)[None] < num_valid
    matcher = Matcher(default_solver=solver, adaptive_solver=False, relative_padding_cost=True)
    pred_idxs = matcher(cost, target_valid, query_valid)[0]
    assert pred_idxs.sort().values.tolist() == list(range(num_queries))
    assert pred_idxs[own_target].tolist() == list(range(len(own_target)))


def test_permute_query_mask():
    """Hungarian matching with 2 seeds for 6 particles: both real queries are trained, scored and predicted, padding is not."""
    inputs, targets = make_event()
    seeds = {hits_of(targets, 4)[0]: 0.9, hits_of(targets, 5)[0]: 0.9}
    model = with_seeds(make_model(window_centring="seed", permute_query_mask=True), inputs, seeds).train()
    model.matcher.relative_padding_cost = True
    with torch.no_grad():  # every query predicts a valid track
        model.tasks[0].net.net[-1].bias.fill_(50.0)
    outputs = model(inputs)
    logits = [outputs[name]["track_hit_valid"]["track_hit_logit"] for name in ("layer_0", "layer_1", "final")]
    outputs, new_targets, losses = model.loss(outputs, targets)
    for (grad,) in torch.autograd.grad(sum(losses[n]["track_hit_valid"]["mask_focal"] for n in ("layer_0", "layer_1", "final")), logits):
        assert (grad.abs().sum(-1) > 0).tolist() == [True, True] + [False] * (NUM_QUERIES - 2)
    assert new_targets["query_mask"].sum() == 2
    assert "query_mask" not in targets
    for name in ("layer_0", "layer_1", "final"):
        if "track_valid" in outputs[name]:
            valid = model.predict(outputs)[name]["track_valid"]["track_valid"]
            assert torch.equal(valid, outputs["encoder"]["layer_query_mask"][name])


def test_complete_assignment_random():
    """Random sizes, down to a single object or query: seeded pairs stay and as many objects as possible get a real query."""
    gen = torch.Generator().manual_seed(0)

    def randint(low, high):
        return int(torch.randint(low, high + 1, (1,), generator=gen))

    for _ in range(100):
        num_objects, num_valid = randint(1, 10), randint(1, 12)
        num_seeded = randint(0, min(num_objects, num_valid))
        seeded = torch.randperm(num_objects, generator=gen)[:num_seeded]
        object_query = torch.full((12,), -1)
        object_query[seeded] = torch.randperm(num_valid, generator=gen)[:num_seeded]
        cost = torch.rand(12, 12, generator=gen)
        out = complete_assignment(object_query, torch.arange(12) < num_objects, torch.arange(12) < num_valid, cost)
        used = out[out >= 0]
        assert len(used.unique()) == len(used) == min(num_objects, num_valid)
        assert (used < num_valid).all()
        assert (out[num_objects:] == -1).all()
        assert torch.equal(out[seeded], object_query[seeded])
