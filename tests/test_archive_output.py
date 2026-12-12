import json

import pytest

from src.utils.archive import atomic_archive


def test_archive_replaces_existing_file_after_all_records_are_written(tmp_path):
    target = tmp_path / "conversation_log.jsonl"
    target.write_text("old archive\n", encoding="utf-8")
    with atomic_archive(target) as output:
        output.write('{"sample": 1}\n')
        assert target.read_text(encoding="utf-8") == "old archive\n"
        output.write('{"sample": 2}\n')

    assert [
        json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()
    ] == [{"sample": 1}, {"sample": 2}]
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("existing", [False, True])
def test_archive_discards_partial_output_on_serialization_error(tmp_path, existing):
    target = tmp_path / "conversation_log.jsonl"
    if existing:
        target.write_text("old archive\n", encoding="utf-8")

    with pytest.raises(TypeError), atomic_archive(target) as output:
        output.write('{"sample": 1}\n')
        output.write(json.dumps(object()))

    if existing:
        assert target.read_text(encoding="utf-8") == "old archive\n"
    assert list(tmp_path.iterdir()) == ([target] if existing else [])
