import pytest
import torch
import torch.nn.functional as F


def _make_gdp(**overrides):
    from snapmind.layers.recurrent.gdp import GatedDeltaProductMixer

    kwargs = dict(
        d_model=32,
        num_value_heads=4,
        value_head_dim=8,
        num_key_heads=2,
        key_head_dim=8,
        conv_kernel_dim=4,
        num_householder=3,
    )
    kwargs.update(overrides)
    return GatedDeltaProductMixer(**kwargs)


def _gdp_reference(mixer, x):
    """Direct per-token/per-head transcription of the GDP equations."""
    batch, seq_len, _ = x.shape
    m = mixer.num_householder
    hv = mixer.num_value_heads
    vd = mixer.value_head_dim
    hk = mixer.num_key_heads
    kd = mixer.key_head_dim
    width = mixer.conv_kernel_dim
    group = hv // hk

    mixed = torch.cat(
        [
            F.linear(x, mixer.v_proj.weight),
            F.linear(x, mixer.k_proj.weight),
            F.linear(x, mixer.q_proj.weight),
        ],
        dim=-1,
    )
    conv_rows = []
    for t in range(seq_len):
        acc = torch.zeros(batch, mixer.conv_dim, dtype=x.dtype)
        for j in range(width):
            src = t - (width - 1) + j
            if src >= 0:
                acc = acc + mixed[:, src, :] * mixer.conv1d.weight[:, 0, j]
        conv_rows.append(acc)
    conv = F.silu(torch.stack(conv_rows, dim=1))
    v, k, q = conv.split([m * hv * vd, m * hk * kd, hk * kd], dim=-1)
    v = v.view(batch, seq_len, m, hv, vd)
    k = k.view(batch, seq_len, m, hk, kd)
    q = q.view(batch, seq_len, hk, kd)
    k = k / torch.sqrt(k.pow(2).sum(-1, keepdim=True) + mixer.l2_norm_eps)
    q = q / torch.sqrt(q.pow(2).sum(-1, keepdim=True) + mixer.l2_norm_eps)
    g = -torch.exp(mixer.A_log) * F.softplus(F.linear(x, mixer.a_proj.weight) + mixer.dt_bias)
    beta = torch.sigmoid(F.linear(x, mixer.b_proj.weight)).view(batch, seq_len, m, hv)

    state = torch.zeros(batch, hv, kd, vd, dtype=x.dtype)
    out = torch.zeros(batch, seq_len, hv, vd, dtype=x.dtype)
    for t in range(seq_len):
        state = state * torch.exp(g[:, t])[:, :, None, None]
        for step in range(m):
            heads = []
            for h in range(hv):
                key = k[:, t, step, h // group, :]
                val = v[:, t, step, h, :]
                err = val - torch.einsum("bkd,bk->bd", state[:, h], key)
                heads.append(
                    state[:, h]
                    + beta[:, t, step, h][:, None, None] * key.unsqueeze(-1) * err.unsqueeze(-2)
                )
            state = torch.stack(heads, dim=1)
        for h in range(hv):
            kh = h // group
            out[:, t, h, :] = torch.einsum(
                "bkd,bk->bd", state[:, h], q[:, t, kh, :] * (kd**-0.5)
            )
    gated = out.reshape(batch, seq_len, hv * vd) * F.silu(F.linear(x, mixer.z_proj.weight))
    grouped = gated.view(batch, seq_len, hk, -1)
    grouped = grouped * torch.rsqrt(grouped.pow(2).mean(-1, keepdim=True) + mixer.norm.eps)
    normed = grouped.reshape(batch, seq_len, hv * vd) * mixer.norm.weight
    return F.linear(normed, mixer.out_proj.weight)


class TestGatedDeltaProductMixer:
    def test_is_stateful_layer(self):
        from snapmind.layers.state import StatefulLayerABC

        mixer = _make_gdp()
        assert isinstance(mixer, StatefulLayerABC)

    def test_parameter_shapes_match_dory2_contract(self):
        mixer = _make_gdp()
        sd = mixer.state_dict()
        assert sd["v_proj.weight"].shape == (3 * 32, 32)
        assert sd["k_proj.weight"].shape == (3 * 16, 32)
        assert sd["q_proj.weight"].shape == (16, 32)
        assert sd["z_proj.weight"].shape == (32, 32)
        assert sd["b_proj.weight"].shape == (3 * 4, 32)
        assert sd["a_proj.weight"].shape == (4, 32)
        assert sd["conv1d.weight"].shape == (3 * 32 + 4 * 16, 1, 4)
        assert sd["A_log"].shape == (4,)
        assert sd["dt_bias"].shape == (4,)
        assert sd["norm.weight"].shape == (32,)
        assert sd["out_proj.weight"].shape == (32, 32)

    def test_init_state_shapes(self):
        mixer = _make_gdp()
        state = mixer.init_state(2, torch.device("cpu"), torch.float32)
        assert state["recurrent"].shape == (2, 4, 8, 8)
        assert state["conv"].shape == (2, 3, 160)

    def test_forward_matches_reference_float32(self):
        torch.manual_seed(0)
        mixer = _make_gdp()
        x = torch.randn(2, 5, 32)
        with torch.no_grad():
            out = mixer(x)
            ref = _gdp_reference(mixer, x)
        assert out.shape == x.shape
        assert torch.allclose(out, ref, atol=1e-4)

    def test_forward_matches_reference_float64(self):
        torch.manual_seed(1)
        mixer = _make_gdp().double()
        x = torch.randn(1, 6, 32, dtype=torch.float64)
        with torch.no_grad():
            out = mixer(x)
            ref = _gdp_reference(mixer, x)
        assert torch.allclose(out, ref, atol=1e-9)

    def test_stateless_matches_initialized_state(self):
        torch.manual_seed(2)
        mixer = _make_gdp()
        x = torch.randn(1, 4, 32)
        layer_state = {"state": mixer.init_state(1, torch.device("cpu"), torch.float32)}
        with torch.no_grad():
            a = mixer(x)
            b = mixer(x, layer_state=layer_state)
        assert torch.allclose(a, b, atol=1e-6)

    def test_chunked_prefill_matches_token_by_token(self):
        torch.manual_seed(3)
        mixer = _make_gdp()
        mixer.eval()
        x = torch.randn(1, 7, 32)
        with torch.no_grad():
            full = mixer(x)
            state = {"state": mixer.init_state(1, torch.device("cpu"), torch.float32)}
            chunks = [mixer(x[:, 0:3], layer_state=state), mixer(x[:, 3:5], layer_state=state)]
            chunks.append(mixer(x[:, 5:6], layer_state=state))
            chunks.append(mixer(x[:, 6:7], layer_state=state))
            chunked = torch.cat(chunks, dim=1)

            single_state = {"state": mixer.init_state(1, torch.device("cpu"), torch.float32)}
            tokens = [mixer(x[:, t : t + 1], layer_state=single_state) for t in range(7)]
            tokenwise = torch.cat(tokens, dim=1)
        assert torch.allclose(chunked, full, atol=1e-4)
        assert torch.allclose(tokenwise, full, atol=1e-4)

    def test_state_updates_and_writes_back(self):
        torch.manual_seed(4)
        mixer = _make_gdp()
        layer_state = {"state": mixer.init_state(1, torch.device("cpu"), torch.float32)}
        before = {k: v.clone() for k, v in layer_state["state"].items()}
        with torch.no_grad():
            mixer(torch.randn(1, 3, 32), layer_state=layer_state)
        assert not torch.equal(layer_state["state"]["recurrent"], before["recurrent"])
        assert not torch.equal(layer_state["state"]["conv"], before["conv"])
        assert layer_state["state"]["recurrent"].shape == before["recurrent"].shape
        assert layer_state["state"]["conv"].shape == before["conv"].shape

    def test_snapshot_restore_state(self):
        torch.manual_seed(5)
        mixer = _make_gdp()
        x = torch.randn(1, 5, 32)
        layer_state = {"state": mixer.init_state(1, torch.device("cpu"), torch.float32)}
        with torch.no_grad():
            first = mixer(x[:, :2], layer_state=layer_state)
            snap = mixer.snapshot_state(layer_state)
            saved = {k: v.clone() for k, v in layer_state["state"].items()}
            a = mixer(x[:, 2:4], layer_state=layer_state)
            mixer.restore_state(layer_state, snap)
            assert torch.equal(layer_state["state"]["recurrent"], saved["recurrent"])
            assert torch.equal(layer_state["state"]["conv"], saved["conv"])
            b = mixer(x[:, 2:4], layer_state=layer_state)
        assert torch.allclose(a, b, atol=1e-6)
        assert first.shape == (1, 2, 32)

    def test_householder_one_supported(self):
        torch.manual_seed(6)
        mixer = _make_gdp(num_householder=1)
        x = torch.randn(1, 4, 32)
        with torch.no_grad():
            out = mixer(x)
            ref = _gdp_reference(mixer, x)
        assert torch.allclose(out, ref, atol=1e-4)

    def test_bfloat16_forward_finite(self):
        torch.manual_seed(7)
        mixer = _make_gdp().to(torch.bfloat16)
        state = mixer.init_state(1, torch.device("cpu"), torch.bfloat16)
        assert state["recurrent"].dtype == torch.bfloat16
        x = torch.randn(1, 4, 32, dtype=torch.bfloat16)
        with torch.no_grad():
            out = mixer(x, layer_state={"state": state})
        assert out.dtype == torch.bfloat16
        assert torch.isfinite(out.float()).all()

    def test_invalid_config_raises(self):
        from snapmind.layers.recurrent.gdp import GatedDeltaProductMixer

        with pytest.raises(ValueError):
            GatedDeltaProductMixer(
                d_model=16,
                num_value_heads=3,
                value_head_dim=4,
                num_key_heads=2,
                key_head_dim=4,
            )
        with pytest.raises(ValueError):
            GatedDeltaProductMixer(
                d_model=16,
                num_value_heads=2,
                value_head_dim=4,
                num_key_heads=1,
                key_head_dim=4,
                num_householder=0,
            )
