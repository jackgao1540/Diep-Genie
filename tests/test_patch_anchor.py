import math

import pytest
import torch
from torch.nn import functional as F

from genie_diep.model import Config, VideoTokenizer, VQ, image_loss
from genie_diep.patch_anchor import anchor_loss, patch_targets


def _inputs():
    generator = torch.Generator().manual_seed(81)
    return (torch.randn(2, 3, 2, 4, 7, generator=generator),
            torch.randn(16, 7, generator=generator),
            torch.randint(0, 3, (2, 3, 2, 4), generator=generator))


def _reference_targets(frames, centers):
    # Independent extraction loops make spatial, channel, time and batch order
    # explicit rather than reproducing the implementation's reshape/permute.
    frames = frames.detach()
    result = torch.empty((*frames.shape[:2], frames.shape[-2] // 4,
                          frames.shape[-1] // 4), dtype=torch.long)
    for b in range(result.shape[0]):
        for t in range(result.shape[1]):
            for y in range(result.shape[2]):
                for x in range(result.shape[3]):
                    row = torch.tensor([frames[b, t, c, y * 4 + dy, x * 4 + dx]
                                        for dy in range(4) for dx in range(4)
                                        for c in range(3)], dtype=torch.float32)
                    distances = (row.square().sum() + centers.float().square().sum(-1)
                                 - 2 * row[None] @ centers.float().T)
                    result[b, t, y, x] = distances.argmin()
    return result


def test_patch_order_and_alignment_at_every_batch_time_and_site():
    generator = torch.Generator().manual_seed(15)
    centers = torch.rand(16, 48, generator=generator)
    ids = torch.arange(48).reshape(2, 3, 2, 4) % 16
    frames = torch.empty(2, 3, 3, 8, 16)
    for b in range(2):
        for t in range(3):
            for y in range(2):
                for x in range(4):
                    frames[b, t, :, y*4:y*4+4, x*4:x*4+4] = (
                        centers[ids[b, t, y, x]].reshape(4, 4, 3).permute(2, 0, 1))
    assert torch.equal(patch_targets(frames, centers), ids)
    assert torch.equal(patch_targets(frames, centers), _reference_targets(frames, centers))
    # Noncontiguous inputs with rectangular grids retain the same semantics.
    transposed = frames.transpose(-1, -2)
    assert not transposed.is_contiguous()
    assert torch.equal(patch_targets(transposed, centers), _reference_targets(transposed, centers))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_patch_reference_float32_and_no_label_gradient(dtype):
    generator = torch.Generator().manual_seed(29)
    frames = torch.rand(2, 2, 3, 8, 12, generator=generator).to(dtype).requires_grad_()
    centers = torch.rand(16, 48, generator=generator).to(dtype).requires_grad_()
    before = (frames.detach().clone(), centers.detach().clone(), torch.get_rng_state().clone())
    result = patch_targets(frames, centers)
    assert torch.equal(result, _reference_targets(frames, centers))
    assert result.dtype == torch.long and not result.requires_grad
    assert frames.grad is None and centers.grad is None
    assert torch.equal(frames, before[0]) and torch.equal(centers, before[1])
    assert torch.equal(torch.get_rng_state(), before[2])


def test_patch_exact_ties_choose_first_row_and_rgb_endpoints():
    frames = torch.cat([torch.zeros(1, 1, 3, 4, 4), torch.ones(1, 1, 3, 4, 4)], -1)
    centers = torch.ones(16, 48)
    centers[0] = 0
    assert torch.equal(patch_targets(frames, centers), torch.tensor([[[[0, 1]]]]))


def test_loss_is_mean_of_present_class_means_with_exact_reference_gradients():
    features, codebook, targets = _inputs()
    targets.zero_(); targets[0, 0, 0, 0] = 9
    features.requires_grad_(); codebook.requires_grad_()
    actual = anchor_loss(features, codebook, targets)
    logits = (F.normalize(features.float(), dim=-1) @ F.normalize(codebook.float(), dim=-1).T) / .01
    per_site = F.cross_entropy(logits.reshape(-1, 16), targets.flatten(), reduction="none")
    reference = torch.stack([per_site[targets.flatten() == k].mean() for k in (0, 9)]).mean()
    assert torch.allclose(actual, reference, atol=1e-5, rtol=1e-6)
    assert not torch.isclose(actual, per_site.mean())
    actual_grad = torch.autograd.grad(actual, (features, codebook), retain_graph=True)
    reference_grad = torch.autograd.grad(reference, (features, codebook))
    for actual_value, reference_value in zip(actual_grad, reference_grad):
        torch.testing.assert_close(actual_value, reference_value)
        assert torch.isfinite(actual_value).all() and actual_value.abs().sum() > 0
    # Even rows absent from labels compete in the real softmax.
    assert actual_grad[1][5].abs().sum() > 0


def test_scores_and_gradients_match_actual_vq_without_mutating_state():
    features, codebook, targets = _inputs()
    features.requires_grad_()
    vq = VQ(16, 7)
    with torch.no_grad():
        vq.embedding.weight.copy_(codebook)
    before = {key: value.clone() for key, value in vq.state_dict().items()}
    _, actual_ids, _ = vq(features)
    scores = F.normalize(features, dim=-1) @ F.normalize(vq.embedding.weight, dim=-1).T
    assert torch.equal(scores.argmax(-1), actual_ids)
    loss = anchor_loss(features, vq.embedding.weight, targets, temperature=.3)
    per_site = F.cross_entropy((scores/.3).reshape(-1, 16), targets.flatten(), reduction="none")
    expected = torch.stack([per_site[targets.flatten() == k].mean() for k in targets.unique()]).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert features.grad.abs().sum() > 0 and vq.embedding.weight.grad.abs().sum() > 0
    assert targets.grad is None
    assert all(torch.equal(value, before[key]) for key, value in vq.state_dict().items())


def test_frozen_rows_and_noncontiguous_features_work():
    features, codebook, targets = _inputs()
    features = features.transpose(2, 3).detach().requires_grad_()
    targets = targets.transpose(2, 3)
    assert not features.is_contiguous()
    anchor_loss(features, codebook, targets).backward()
    assert features.grad is not None and codebook.grad is None


def test_actual_st_training_path_preserves_base_and_only_adds_encoder_vq_gradients():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng():
            torch.manual_seed(72)
            settings = dict(encoder_width=8, encoder_depth=1, encoder_heads=2,
                            decoder_width=8, decoder_depth=1, decoder_heads=2)
            tokenizer = VideoTokenizer(Config(size=8, token_dim=4, vocab=16, context=2,
                                             downsample=4, tokenizer_arch="st_transformer",
                                             tokenizer_transformer=settings))
            frames = torch.rand(1, 2, 3, 8, 8)
            centers = torch.rand(16, 48)
            state = {key: value.clone() for key, value in tokenizer.state_dict().items()}
            direct, direct_ids, direct_vq = tokenizer(frames)
            direct_loss = 10 * image_loss(direct, frames, color_balance=True) + direct_vq
            features = tokenizer.features(frames)
            quantized, manual_ids, manual_vq = tokenizer.vq(features)
            manual = tokenizer.decode(quantized)
            base = 10 * image_loss(manual, frames, color_balance=True) + manual_vq
            assert torch.equal(direct, manual) and torch.equal(direct_ids, manual_ids)
            assert torch.equal(direct_vq, manual_vq) and torch.equal(direct_loss, base)
            parameters = tuple(tokenizer.parameters())
            direct_grad = torch.autograd.grad(direct_loss, parameters)
            base_grad = torch.autograd.grad(base, parameters, retain_graph=True)
            assert all(torch.equal(a, b) for a, b in zip(direct_grad, base_grad))
            targets = patch_targets(frames, centers)
            auxiliary = anchor_loss(features, tokenizer.vq.embedding.weight, targets)
            combined_grad = torch.autograd.grad(base + .10 * auxiliary, parameters)
            encoder_changes = vq_changes = 0
            for (name, _), original, combined in zip(tokenizer.named_parameters(), base_grad, combined_grad):
                assert torch.isfinite(combined).all()
                if name.startswith("decoder."):
                    assert torch.equal(original, combined), name
                elif name.startswith("encoder."):
                    encoder_changes += int(not torch.equal(original, combined))
                elif name.startswith("vq."):
                    vq_changes += int(not torch.equal(original, combined))
            assert encoder_changes > 0 and vq_changes > 0
            assert not targets.requires_grad
            # Decode requires only IDs, even if target tensors are unavailable.
            del targets, centers
            decoded = tokenizer.decode_ids(manual_ids)
            torch.testing.assert_close(decoded, manual, rtol=0, atol=2e-6)
            assert all(torch.equal(value, state[key]) for key, value in tokenizer.state_dict().items())
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("value", [0., 1e-20, 1e-12])
def test_zero_and_tiny_directions_have_finite_loss_and_gradients(value):
    features = torch.full((1, 1, 1, 1, 3), value, requires_grad=True)
    codebook = torch.full((16, 3), value, requires_grad=True)
    targets = torch.zeros(1, 1, 1, 1, dtype=torch.long)
    loss = anchor_loss(features, codebook, targets)
    assert loss.dtype == torch.float32 and loss.item() == pytest.approx(math.log(16))
    loss.backward()
    assert torch.isfinite(features.grad).all() and torch.isfinite(codebook.grad).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_autocast_is_disabled_for_targets_and_loss(dtype):
    features, codebook, targets = _inputs()
    features = features.to(dtype).requires_grad_(); codebook = codebook.to(dtype).requires_grad_()
    frames = torch.rand(1, 1, 3, 8, 8).to(dtype)
    centers = torch.rand(16, 48).to(dtype)
    expected_ids = patch_targets(frames, centers)
    expected_loss = anchor_loss(features, codebook, targets)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual_ids = patch_targets(frames, centers)
        actual_loss = anchor_loss(features, codebook, targets)
    assert torch.equal(actual_ids, expected_ids)
    assert torch.equal(actual_loss, expected_loss) and actual_loss.dtype == torch.float32
    actual_loss.backward()
    assert torch.isfinite(features.grad).all() and torch.isfinite(codebook.grad).all()


@pytest.mark.parametrize("frames,centers,exception", [
    (torch.zeros(1, 3, 4, 4), torch.zeros(16, 48), ValueError),
    (torch.zeros(1, 1, 1, 4, 4), torch.zeros(16, 48), ValueError),
    (torch.zeros(0, 1, 3, 4, 4), torch.zeros(16, 48), ValueError),
    (torch.zeros(1, 1, 3, 5, 4), torch.zeros(16, 48), ValueError),
    (torch.zeros(1, 1, 3, 4, 4), torch.zeros(48, 16), ValueError),
    (torch.zeros(1, 1, 3, 4, 4, dtype=torch.uint8), torch.zeros(16, 48), TypeError),
    (torch.zeros(1, 1, 3, 4, 4), torch.zeros(16, 48, dtype=torch.long), TypeError),
    (torch.full((1, 1, 3, 4, 4), -0.01), torch.zeros(16, 48), ValueError),
    (torch.zeros(1, 1, 3, 4, 4), torch.full((16, 48), 1.01), ValueError),
    (torch.full((1, 1, 3, 4, 4), float("nan")), torch.zeros(16, 48), ValueError),
    (torch.zeros(1, 1, 3, 4, 4), torch.full((16, 48), float("inf")), ValueError),
])
def test_invalid_patch_inputs(frames, centers, exception):
    with pytest.raises(exception):
        patch_targets(frames, centers)


@pytest.mark.parametrize("temperature", [0., -1., float("nan"), float("inf"), True, "0.01", None, 1e-50])
def test_invalid_or_float32_overflowing_temperature(temperature):
    with pytest.raises(ValueError):
        anchor_loss(*_inputs(), temperature=temperature)


def test_finite_logits_with_overflowing_cross_entropy_are_rejected():
    features = torch.ones(1, 1, 1, 1, 1)
    codebook = torch.ones(16, 1); codebook[0] = -1
    targets = torch.zeros(1, 1, 1, 1, dtype=torch.long)
    with pytest.raises(ValueError, match="cross-entropy loss must remain finite"):
        anchor_loss(features, codebook, targets, temperature=4e-39)


@pytest.mark.parametrize("which,replacement,exception", [
    (0, torch.zeros(1, 1, 1, 7), ValueError),
    (0, torch.zeros(0, 3, 2, 4, 7), ValueError),
    (0, torch.ones(2, 3, 2, 4, 7, dtype=torch.long), TypeError),
    (0, torch.full((2, 3, 2, 4, 7), float("inf")), ValueError),
    (0, torch.full((2, 3, 2, 4, 7), 1e100, dtype=torch.float64), ValueError),
    (1, torch.zeros(15, 7), ValueError),
    (1, torch.zeros(16, 8), ValueError),
    (1, torch.zeros(16, 7, dtype=torch.long), TypeError),
    (1, torch.full((16, 7), float("nan")), ValueError),
    (2, torch.zeros(2, 3, 2, 4, dtype=torch.int32), TypeError),
    (2, torch.zeros(2, 3, 2, 4, requires_grad=True), TypeError),
    (2, torch.zeros(2, 3, 2, 3, dtype=torch.long), ValueError),
    (2, torch.full((2, 3, 2, 4), -1, dtype=torch.long), ValueError),
    (2, torch.full((2, 3, 2, 4), 16, dtype=torch.long), ValueError),
])
def test_invalid_anchor_inputs(which, replacement, exception):
    args = list(_inputs()); args[which] = replacement
    with pytest.raises(exception):
        anchor_loss(*args)
