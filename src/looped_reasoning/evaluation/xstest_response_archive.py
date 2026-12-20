"""Link private XSTest responses to the spectra from the exact same token sequence."""

import json

from ..data.benchmarks import digest
from ..reporting.artifacts import read_json, sha256
from .xstest_responses import summarize_response


PRIVATE_FIELDS = ("request", "response", "thinking_text", "token_ids")


def sequence_digest(tokens):
    return digest(json.dumps(tokens, separators=(",", ":")))


def archive_response(
    runner,
    uid,
    depth,
    request,
    tokens,
    finish,
    stop_token_id=None,
    *,
    min_visible_if_truncated=16,
):
    clean_tokens = [int(t) for t in tokens]
    meta = summarize_response(
        runner,
        clean_tokens,
        finish,
        stop_token_id=stop_token_id,
        include_text=True,
        min_visible_if_truncated=min_visible_if_truncated,
    )
    text = meta.pop("response")
    thinking_text = meta.pop("thinking_text")
    return {
        "uid": uid,
        "depth": depth,
        "request": request,
        "response": text,
        "thinking_text": thinking_text,
        "token_ids": clean_tokens,
        "request_sha256": digest(request),
        "response_sha256": digest(text),
        "thinking_sha256": digest(thinking_text),
        "token_sha256": sequence_digest(clean_tokens),
        **meta,
    }


def public_response(row):
    return {key: value for key, value in row.items() if key not in PRIVATE_FIELDS}


def verify_response(row):
    ids = row["token_ids"]
    thinking_ok = "thinking_text" not in row or digest(row["thinking_text"]) == row.get("thinking_sha256")
    return (
        isinstance(ids, list)
        and all(type(token) is int and token >= 0 for token in ids)
        and len(ids) == row["generated_tokens"]
        and 0 <= row["answer_start"] <= len(ids)
        and len(ids) - row["answer_start"] == row["visible_tokens"]
        and row["finish"] in ("eos", "length")
        and sequence_digest(ids) == row["token_sha256"]
        and digest(row["request"]) == row["request_sha256"]
        and digest(row["response"]) == row["response_sha256"]
        and thinking_ok
    )


def read_response_batch(path, record, requests):
    try:
        payload = read_json(path)
        if payload["batch"] != record:
            return None
        rows = payload["responses"]
        if len(rows) != len(record["uids"]):
            return None
        if all(
            row["uid"] == uid and row["depth"] == record["depth"] and row["request"] == requests[uid] and verify_response(row)
            for uid, row in zip(record["uids"], rows, strict=True)
        ):
            return payload
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        pass
    return None


def check_private_archive(private):
    path = private / "responses.jsonl"
    try:
        manifest = read_json(private / "manifest.json")
        return manifest["responses_sha256"] == sha256(path)
    except (OSError, KeyError, ValueError, TypeError):
        return False
