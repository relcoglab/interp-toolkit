import pytest

from src.interp_toolkit import get_hook_dimensions


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("blocks.0.hook_resid_post", ("batch", "position", "d_model")),
        ("attn.hook_q", ("batch", "position", "head", "d_head")),
        ("blocks.12.attn.hook_pattern", ("batch", "head", "query_position", "key_position")),
        ("attn.hook_result", ("batch", "position", "head", "d_model")),
        ("blocks.1.mlp.hook_post", ("batch", "position", "d_mlp")),
        ("hook_embed", ("batch", "position", "d_model")),
        ("ln_final.hook_scale", ("batch", "position", "1")),
        ("blocks.1.ln1.hook_normalized", ("batch", "position", "d_model")),
    ],
)
def test_get_hook_dimensions(name, expected):
    assert get_hook_dimensions(name) == expected


@pytest.mark.parametrize("name", ["blocks.0.attn.hook_unknown", "blocks.x.hook_resid_post", "blocks.0.hook_embed"])
def test_get_hook_dimensions_rejects_unknown_names(name):
    with pytest.raises(ValueError, match="Unsupported hook name"):
        get_hook_dimensions(name)
