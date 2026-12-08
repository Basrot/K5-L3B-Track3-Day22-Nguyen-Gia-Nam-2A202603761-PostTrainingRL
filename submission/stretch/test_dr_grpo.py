"""S4: literal hand calculations distinguish three loss normalizations."""

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages


def test_signed_clipping_and_fixed_length_hand_calculation():
    from submission.stretch.dr_grpo import dr_grpo_loss
    # A=+1, ratio=1.5 -> -min(1.5,1.2)=-1.2.
    # A=-1, ratio=0.5 -> -min(-0.5,-0.8)=+0.8.
    positive = clipped_token_loss(1.5, 1.0)
    negative = clipped_token_loss(0.5, -1.0)
    assert positive == pytest.approx(-1.2)
    assert negative == pytest.approx(0.8)
    losses = [[positive], [negative, negative, negative]]
    mask = [[1], [1, 1, 1]]
    assert aggregate_loss(losses, mask, 'grpo') == pytest.approx(-0.2)
    assert aggregate_loss(losses, mask, 'dapo') == pytest.approx(0.3)
    assert dr_grpo_loss(losses, mask, 4) == pytest.approx(0.15)


def test_centered_advantages_without_reward_std_scaling():
    from submission.stretch.dr_grpo import dr_grpo_loss
    advantages, _ = group_advantages([1.0, 0.0], G=2, scale='none')
    assert advantages == [0.5, -0.5]
    losses = [[clipped_token_loss(1.0, advantages[0])],
              [clipped_token_loss(1.0, advantages[1])] * 3]
    # (-0.5 + 3*0.5)/(2*4) = 0.125; not group-std normalized.
    assert dr_grpo_loss(losses, [[1], [1, 1, 1]], 4) == pytest.approx(0.125)


def test_masked_padding_contributes_nothing():
    from submission.stretch.dr_grpo import dr_grpo_loss
    assert dr_grpo_loss([[-1.2, 999], [0.8, 0.8, 0.8]],
                        [[1, 0], [1, 1, 1]], 4) == pytest.approx(0.15)


def test_empty_rows_keep_batch_denominator_and_zero_tokens_return_zero():
    from submission.stretch.dr_grpo import dr_grpo_loss
    assert dr_grpo_loss([[], [2.0]], [[], [1]], 4) == 0.25
    assert dr_grpo_loss([[5.0]], [[0]], 4) == 0.0
    assert dr_grpo_loss([], [], 4) == 0.0


def test_constant_length_scales_loss_inversely():
    from submission.stretch.dr_grpo import dr_grpo_loss
    assert dr_grpo_loss([[2.0]], [[1]], 4) == 0.5
    assert dr_grpo_loss([[2.0]], [[1]], 8) == 0.25


@pytest.mark.parametrize("losses,mask,length", [
    ([[1]], [[1]], 0), ([[1]], [[1]], True), ([[1]], [[1]], 2.0),
    ([[1, 2, 3]], [[1, 1, 1]], 2),
    ([[1]], [], 2), ([[1, 2]], [[1]], 2),
    ([[1]], [[True]], 2), ([[1]], [[2]], 2),
    ([[float('nan')]], [[0]], 2), ([[float('inf')]], [[1]], 2),
    ([[True]], [[1]], 2), (None, [], 2), ([1], [[1]], 2),
])
def test_rejects_invalid_numeric_shape_and_length_inputs(losses, mask, length):
    from submission.stretch.dr_grpo import dr_grpo_loss
    with pytest.raises(ValueError):
        dr_grpo_loss(losses, mask, length)
