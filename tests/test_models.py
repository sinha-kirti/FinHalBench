from finhalb.src.models.adapters import available_families, get_adapter


def test_available_families_include_requested_labels():
    families = available_families()
    assert "chatgpt" in families
    assert "llama" in families
    assert "claude" in families


def test_family_adapters_return_output():
    contexts = [{"text": "Acme Corp is headquartered in New York."}]
    for family in available_families():
        adapter = get_adapter(family)
        output = adapter.generate("Where is Acme Corp headquartered?", contexts)
        assert output.family == family
        assert output.answer
