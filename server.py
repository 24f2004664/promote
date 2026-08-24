import json
import math
import re
from datetime import datetime, timezone, timedelta

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()

SAFE_INT = 9007199254740991

TIME_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T"
    r"(\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d{1,3}))?"
    r"(Z|[+-]\d{2}:\d{2})$"
)

VERSION_RE = re.compile(r"^[1-9][0-9]*$")

# Replay cache.
REPLAYS = {}


def utf8(value):
    return value.encode("utf-8")


def compact(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def sorted_codes(codes):
    return sorted(set(codes), key=utf8)


def finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def safe_nonnegative_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= SAFE_INT
    )


def canonical_version(value):
    if not isinstance(value, str):
        return False

    if VERSION_RE.fullmatch(value) is None:
        return False

    try:
        return int(value) <= SAFE_INT
    except Exception:
        return False


def parse_time(value):
    if not isinstance(value, str):
        return None

    match = TIME_RE.fullmatch(value)

    if match is None:
        return None

    (
        year,
        month,
        day,
        hour,
        minute,
        second,
        fraction,
        offset,
    ) = match.groups()

    year = int(year)
    month = int(month)
    day = int(day)
    hour = int(hour)
    minute = int(minute)
    second = int(second)

    if fraction is None:
        microsecond = 0
    else:
        microsecond = int(fraction.ljust(3, "0")) * 1000

    if offset == "Z":
        tz = timezone.utc
    else:
        sign = 1 if offset[0] == "+" else -1
        oh = int(offset[1:3])
        om = int(offset[4:6])

        if oh > 14:
            return None

        if om > 59:
            return None

        if oh == 14 and om != 0:
            return None

        tz = timezone(
            sign * timedelta(
                hours=oh,
                minutes=om,
            )
        )

    try:
        dt = datetime(
            year,
            month,
            day,
            hour,
            minute,
            second,
            microsecond,
            tzinfo=tz,
        )
    except ValueError:
        return None

    return dt.astimezone(timezone.utc)


def valid_range(value):
    return (
        finite(value)
        and 0 <= float(value) <= 1
    )


def valid_digest(value):
    return (
        isinstance(value, str)
        and len(value) > 0
    )


def valid_policy(policy):
    if not isinstance(policy, dict):
        return False

    required = {
        "datasetDigest",
        "schemaDigest",
        "maxAgeSeconds",
        "accuracyFloor",
        "requiredSlices",
        "maxLatencyMs",
        "maxSizeBytes",
        "minImprovement",
    }

    if set(policy.keys()) != required:
        return False

    if not valid_digest(policy["datasetDigest"]):
        return False

    if not valid_digest(policy["schemaDigest"]):
        return False

    if not safe_nonnegative_int(
        policy["maxAgeSeconds"]
    ):
        return False

    if not valid_range(
        policy["accuracyFloor"]
    ):
        return False

    if not isinstance(
        policy["requiredSlices"],
        dict,
    ):
        return False

    for name, floor in policy["requiredSlices"].items():
        if not isinstance(name, str):
            return False

        if not valid_range(floor):
            return False

    if not finite(policy["maxLatencyMs"]):
        return False

    if float(policy["maxLatencyMs"]) < 0:
        return False

    if not safe_nonnegative_int(
        policy["maxSizeBytes"]
    ):
        return False

    if not valid_range(
        policy["minImprovement"]
    ):
        return False

    return True


def valid_evaluation_shape(evaluation):
    if not isinstance(evaluation, dict):
        return False

    return set(evaluation.keys()) == {
        "createdAt",
        "artifactDigest",
        "datasetDigest",
        "schemaDigest",
        "accuracy",
        "latencyMs",
        "sizeBytes",
        "slices",
    }


def valid_version_shape(version):
    if not isinstance(version, dict):
        return False

    if set(version.keys()) != {
        "version",
        "artifactDigest",
        "tags",
        "evaluation",
    }:
        return False

    if not isinstance(
        version["artifactDigest"],
        str,
    ):
        return False

    if not isinstance(version["tags"], dict):
        return False

    evaluation = version["evaluation"]

    if evaluation is None:
        return True

    return valid_evaluation_shape(evaluation)


def gate_version(version, as_of, policy):
    codes = set()

    version_id = version.get("version")

    if not canonical_version(version_id):
        codes.add("INVALID_VERSION")
        return codes

    if not valid_version_shape(version):
        codes.add("INVALID_VERSION")
        return codes

    evaluation = version["evaluation"]

    if evaluation is None:
        codes.add("MISSING_EVALUATION")
        return codes

    created = parse_time(
        evaluation["createdAt"]
    )

    if created is None:
        codes.add("INVALID_TIMESTAMP")
    else:
        if created > as_of:
            codes.add("FUTURE_EVALUATION")
        else:
            age = (
                as_of - created
            ).total_seconds()

            if age > policy["maxAgeSeconds"]:
                codes.add("STALE_EVALUATION")

    accuracy = evaluation["accuracy"]
    latency = evaluation["latencyMs"]
    size = evaluation["sizeBytes"]

    # All three must be finite.
    if (
        not finite(accuracy)
        or not finite(latency)
        or not finite(size)
    ):
        codes.add("NON_FINITE")

    if finite(accuracy):
        if not 0 <= float(accuracy) <= 1:
            codes.add("METRIC_RANGE")

    if finite(latency):
        if float(latency) < 0:
            codes.add("METRIC_RANGE")

    if finite(size):
        if (
            float(size) < 0
            or not float(size).is_integer()
            or int(size) > SAFE_INT
        ):
            codes.add("METRIC_RANGE")

    # Evidence lineage.
    if (
        evaluation["artifactDigest"]
        != version["artifactDigest"]
    ):
        codes.add("ARTIFACT_MISMATCH")

    if (
        evaluation["datasetDigest"]
        != policy["datasetDigest"]
    ):
        codes.add("DATASET_MISMATCH")

    if (
        evaluation["schemaDigest"]
        != policy["schemaDigest"]
    ):
        codes.add("SCHEMA_MISMATCH")

    # Aggregate gates.
    if (
        finite(accuracy)
        and 0 <= float(accuracy) <= 1
        and float(accuracy)
        < float(policy["accuracyFloor"])
    ):
        codes.add("ACCURACY_FLOOR")

    if (
        finite(latency)
        and float(latency)
        > float(policy["maxLatencyMs"])
    ):
        codes.add("LATENCY_LIMIT")

    if (
        finite(size)
        and float(size) >= 0
        and float(size).is_integer()
        and int(size)
        > policy["maxSizeBytes"]
    ):
        codes.add("SIZE_LIMIT")

    # Required slices.
    slices = evaluation["slices"]

    if not isinstance(slices, dict):
        for name in policy["requiredSlices"]:
            codes.add(
                f"MISSING_SLICE:{name}"
            )
    else:
        for name, floor in policy["requiredSlices"].items():

            if name not in slices:
                codes.add(
                    f"MISSING_SLICE:{name}"
                )
                continue

            value = slices[name]

            if not finite(value):
                codes.add(
                    f"SLICE_RANGE:{name}"
                )
                continue

            if not 0 <= float(value) <= 1:
                codes.add(
                    f"SLICE_RANGE:{name}"
                )
                continue

            if float(value) < float(floor):
                codes.add(
                    f"SLICE_FLOOR:{name}"
                )

    return codes


def rank_key(version):
    evaluation = version["evaluation"]

    return (
        -float(evaluation["accuracy"]),
        float(evaluation["latencyMs"]),
        int(evaluation["sizeBytes"]),
        int(version["version"]),
    )


def build_failed_gates(failed):
    return {
        version: sorted_codes(codes)
        for version, codes in sorted(
            failed.items(),
            key=lambda item: utf8(item[0]),
        )
    }


def invalid_response():
    return JSONResponse(
        {"error": "INVALID_INPUT"},
        status_code=400,
    )


@app.post("/promote")
async def promote(request: Request):
    try:
        body = await request.json()
    except Exception:
        return invalid_response()

    if not isinstance(body, dict):
        return invalid_response()

    # Exact top-level request shape.
    if set(body.keys()) != {
        "asOf",
        "championVersion",
        "policy",
        "versions",
    }:
        return invalid_response()

    if not isinstance(
        body["championVersion"],
        str,
    ):
        return invalid_response()

    as_of = parse_time(body["asOf"])

    if as_of is None:
        return invalid_response()

    policy = body["policy"]

    if not valid_policy(policy):
        return invalid_response()

    versions = body["versions"]

    if not isinstance(versions, list):
        return invalid_response()

    champion = body["championVersion"]

    # --------------------------------------------------------
    # Replay identical request.
    # --------------------------------------------------------

    fingerprint = compact(body)

    if fingerprint in REPLAYS:
        return JSONResponse(
            REPLAYS[fingerprint]
        )

    # --------------------------------------------------------
    # Process every version occurrence.
    # --------------------------------------------------------

    failed = {}
    canonical_versions = []
    seen = set()

    for version in versions:
        if not isinstance(version, dict):
            # There is no valid version identifier to attach
            # a failedGates entry to.
            continue

        version_id = version.get("version")

        # Noncanonical version.
        if not canonical_version(version_id):
            if isinstance(version_id, str):
                failed.setdefault(
                    version_id,
                    set(),
                ).add("INVALID_VERSION")
            continue

        # Duplicate occurrence.
        if version_id in seen:
            failed.setdefault(
                version_id,
                set(),
            ).add("DUPLICATE_VERSION")
            continue

        seen.add(version_id)

        # Malformed version object.
        if not valid_version_shape(version):
            failed.setdefault(
                version_id,
                set(),
            ).add("INVALID_VERSION")
            continue

        canonical_versions.append(version)

    # --------------------------------------------------------
    # Apply all evidence/gates.
    # --------------------------------------------------------

    eligible = []

    for version in canonical_versions:
        version_id = version["version"]

        codes = gate_version(
            version,
            as_of,
            policy,
        )

        if codes:
            failed.setdefault(
                version_id,
                set(),
            ).update(codes)
        else:
            eligible.append(version)

    # --------------------------------------------------------
    # Champion evidence must be valid.
    # --------------------------------------------------------

    champion_obj = None

    for version in eligible:
        if version["version"] == champion:
            champion_obj = version
            break

    eligible_sorted = sorted(
        eligible,
        key=rank_key,
    )

    eligible_ids = [
        version["version"]
        for version in eligible_sorted
    ]

    # Invalid champion => block, null selection.
    if champion_obj is None:
        response = {
            "action": "block",
            "championVersion": champion,
            "selectedVersion": None,
            "eligibleVersions": eligible_ids,
            "failedGates": build_failed_gates(
                failed
            ),
            "aliasMutation": None,
            "evidence": None,
        }

        REPLAYS[fingerprint] = response

        return JSONResponse(response)

    # --------------------------------------------------------
    # Winner.
    # --------------------------------------------------------

    best = eligible_sorted[0]

    selected = champion_obj
    action = "retain"
    alias_mutation = None

    if best["version"] != champion:

        champion_accuracy = float(
            champion_obj["evaluation"]["accuracy"]
        )

        challenger_accuracy = float(
            best["evaluation"]["accuracy"]
        )

        improvement = round(
            challenger_accuracy
            - champion_accuracy,
            12,
        )

        if (
            improvement
            >= float(policy["minImprovement"])
        ):
            action = "promote"
            selected = best

            alias_mutation = {
                "alias": "champion",
                "version": best["version"],
            }

    response = {
        "action": action,
        "championVersion": champion,
        "selectedVersion": selected["version"],
        "eligibleVersions": eligible_ids,
        "failedGates": build_failed_gates(
            failed
        ),
        "aliasMutation": alias_mutation,
        "evidence": selected["evaluation"],
    }

    # Identical replay returns the exact same response.
    REPLAYS[fingerprint] = response

    return JSONResponse(response)
