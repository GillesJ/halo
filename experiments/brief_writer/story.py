"""Load the authors' complete Tell Me a Story validation release."""

import json
from zipfile import ZipFile

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from records import sha256_text, source_file

KEY_REVISION = "e4910ea1d2bae82efcaf8ba9fde50ab3a419320e"
STORY_SOURCES = {
    "tellmeastory": {
        "filename": "tell-me-a-story-validation_encrypted.jsonl",
        "revision": "1732284998986520",
        "sha256": "7f4cfe987c05d387233de2418304eb68a8081609d02f05a9161209f69466353d",
        "url": "https://storage.googleapis.com/tell-me-a-story/tell-me-a-story-validation_encrypted.jsonl"
        "?generation=1732284998986520",
    },
    "tellmeastory_keys": {
        "filename": "tell-me-a-story-keys.zip",
        "revision": KEY_REVISION,
        "sha256": "188bcd13c194d2b034a276103b7ae17878b35b6223dac1e15bb0cd6a0e263391",
        "url": f"https://raw.githubusercontent.com/google-deepmind/tell_me_a_story/{KEY_REVISION}/keys.zip",
    },
}


def official_examples(cache):
    encrypted = source_file(cache, STORY_SOURCES["tellmeastory"])
    with ZipFile(source_file(cache, STORY_SOURCES["tellmeastory_keys"])) as keys:
        private_key = serialization.load_pem_private_key(keys.read("keys/private_key.pem"), password=None)
        key = private_key.decrypt(
            keys.read("keys/skey.key"),
            padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
        )
    for line in Fernet(key).decrypt(encrypted.read_bytes()).splitlines():
        yield json.loads(line)


def story_rows(cache):
    for row in official_examples(cache):
        yield (
            row["example_id"],
            row["example_id"],
            "Fiction",
            {"prompt": row["inputs"], "language": "en", "reference_sha256": sha256_text(row["targets"])},
        )
