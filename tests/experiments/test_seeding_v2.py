import numpy as np
import torch

from reframe.experiments.seeding import SeedStreamsV2, get_state, randn, set_state


def test_no_repeated_noise_vectors_at_the_size_of_the_extension():
    """D-029: 192 states x 288 draws with one generator per (state, draw) key (the worst case of the old scheme)."""
    st = SeedStreamsV2(0, "can_dppo_e5000|probe")
    rows = np.stack([st.np_gen("probe_noise", s, b, d).standard_normal(28) for s in range(192) for b in range(3) for d in range(96)])
    assert len(rows) == 55296 and len(np.unique(rows.round(12), axis=0)) == len(rows)
    ints = [st.int_seed("environment", s, n) for s in range(16) for n in range(500)]
    assert len(set(ints)) == len(ints)


def test_streams_shared_across_methods_distinct_across_names_and_state_roundtrip():
    a, b = SeedStreamsV2(3, "t"), SeedStreamsV2(3, "t")
    assert a.entropy == b.entropy and a.np_gen("policy_noise").standard_normal(5).tolist() == b.np_gen("policy_noise").standard_normal(5).tolist()
    assert a.np_gen("policy_noise").standard_normal(3).tolist() != a.np_gen("minibatch").standard_normal(3).tolist()
    assert a.np_gen("evaluation", 1, 1).standard_normal(3).tolist() != a.np_gen("evaluation", 2, 1).standard_normal(3).tolist()
    assert SeedStreamsV2(4, "t").int_seed("environment", 0, 0) != a.int_seed("environment", 0, 0)
    g = a.np_gen("policy_noise"); randn(g, 8, 28); s = get_state(g); x1 = randn(g, 4, 28)
    set_state(g, s)
    assert torch.equal(x1, randn(g, 4, 28)) and x1.dtype == torch.float32
    m = randn(a.np_gen("policy_noise"), 200000, 28)
    assert abs(m.mean()) < 0.01 and abs(m.std() - 1) < 0.01
