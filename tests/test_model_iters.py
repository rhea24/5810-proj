"""Tests of the reader's optional self-attention layers."""
import torch

from omr.models.crnn import CRNN


def _small(**kw):
    torch.manual_seed(0)
    return CRNN(n_sem=12, n_agn=0, height=32, channels=(4, 8, 8, 16), d_model=32, rnn_hidden=16, **kw).eval()


def test_reader_without_attention_layers_is_the_reader_it_always_was():
    m = _small()
    assert m.attn is None
    assert not any(k.startswith("attn.") for k in m.state_dict())
    assert "attn_layers" not in m.config()
    CRNN(**m.config()).load_state_dict(m.state_dict())


def test_attention_layers_start_as_the_identity_and_round_trip():
    plain = _small()
    m = _small(attn_layers=2)
    missing, unexpected = m.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("attn.") for k in missing)
    x = torch.rand(3, 1, 32, 96)
    widths = torch.tensor([96, 80, 48])
    with torch.no_grad():
        a, _, la = plain(x, widths)
        b, _, lb = m(x, widths)
    assert torch.equal(la, lb)
    assert torch.allclose(a, b, atol=1e-6)
    assert m.config()["attn_layers"] == 2
    again = CRNN(**m.config())
    again.load_state_dict(m.state_dict())


def test_attention_layers_change_the_output_once_a_gate_opens_and_ignore_padding():
    m = _small(attn_layers=1)
    with torch.no_grad():
        m.attn.gates[0].fill_(0.5)
    x = torch.rand(2, 1, 32, 96)
    widths = torch.tensor([96, 48])
    with torch.no_grad():
        both, _, lengths = m(x, widths)
        alone, _, _ = m(x[1:, :, :, :48], widths[1:])
        closed = _small(attn_layers=1)
        closed.load_state_dict(m.state_dict())
        closed.attn.gates[0].fill_(0.0)
        shut, _, _ = closed(x, widths)
    L = int(lengths[1])
    assert not torch.allclose(both, shut, atol=1e-4)
    assert torch.allclose(both[1, :L], alone[0, :L], atol=1e-4)
