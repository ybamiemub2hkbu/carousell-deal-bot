from scripts.compare_models import disagreements, field_agreement, null_rate

A = [{"ram_gb": 16, "brand": "Apple", "storage_gb": None}, {"ram_gb": 8, "brand": "Dell", "storage_gb": 512}]
B = [{"ram_gb": 16, "brand": "Apple", "storage_gb": 256}, {"ram_gb": 16, "brand": "Dell", "storage_gb": 512}]


def test_agreement_only_counts_fields_where_both_models_answered():
    result = field_agreement(A, B, fields=("ram_gb", "brand", "storage_gb"))
    assert result == {"ram_gb": (1, 2), "brand": (2, 2), "storage_gb": (1, 1)}


def test_disagreements_lists_only_real_conflicts():
    assert disagreements(A[1], B[1], fields=("ram_gb", "brand")) == ["ram_gb"]
    assert disagreements(A[0], B[0], fields=("storage_gb",)) == []   # one side missing is not a conflict


def test_null_rate():
    assert null_rate(A, "storage_gb") == 0.5 and null_rate([], "x") == 0.0
