import json
from zipfile import ZipFile

import story
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from records import file_sha256, sha256_text


def test_official_format_keeps_prompt_order_and_excludes_human_references(tmp_path, monkeypatch):
    examples = [
        {"example_id": "b", "inputs": "First brief\nwith detail.", "targets": "First human story."},
        {"example_id": "a", "inputs": "Another brief.", "targets": "Second human story."},
    ]
    key = Fernet.generate_key()
    encrypted = tmp_path / story.STORY_SOURCES["tellmeastory"]["filename"]
    encrypted.write_bytes(Fernet(key).encrypt("\n".join(map(json.dumps, examples)).encode()))
    archive = tmp_path / story.STORY_SOURCES["tellmeastory_keys"]["filename"]
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    with ZipFile(archive, "w") as keys:
        keys.writestr(
            "keys/private_key.pem",
            private.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
            ),
        )
        keys.writestr(
            "keys/skey.key",
            private.public_key().encrypt(
                key, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None)
            ),
        )
    for spec in story.STORY_SOURCES.values():
        monkeypatch.setitem(spec, "sha256", file_sha256(tmp_path / spec["filename"]))

    assert list(story.story_rows(tmp_path)) == [
        (
            row["example_id"],
            row["example_id"],
            "Fiction",
            {"prompt": row["inputs"], "language": "en", "reference_sha256": sha256_text(row["targets"])},
        )
        for row in examples
    ]
