import hashlib
import json
import math
import re
from datetime import datetime, timezone, timedelta

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()

# Persistent state while the Render instance is running.
# Stores the last successful alias mutation for idempotent replay.
STATE = {
    "alias": None,
    "version": None,
}

SAFE_INT = 9007199254740991

TIME_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T"
    r"(\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d{1,3}))?"
    r"(Z|[+-]\d{2}:\d{2})$"
)

VERSION_RE = re.compile(r"^[1-9][0-9]*$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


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
    return (
        isinstance(value, str)
        and VERSION_RE.fullmatch(value) is not None
        and int(value) <= SAFE_INT
    )


def parse_time(value):
    if not isinstance(value, str):
        return None

    m = TIME_RE.fullmatch(value)

    if not m:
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
    ) = m.groups()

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
    return finite(value) and 0 <= float(value) <= 1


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

    for name, value in policy[
        "requiredSlices"
    ].items():
        if not isinstance(name, str):
            return False

        if not valid_range(value):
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

    required = {
        "createdAt",
        "artifactDigest",
        "datasetDigest",
        "schemaDigest",
        "accuracy",
        "latencyMs",
        "sizeBytes",
        "slices",
    }

    return set(evaluation.keys()) == required


def version_shape_valid(version):
    if not isinstance(version, dict):
        return False

    required = {
        "version",
        "artifactDigest",
        "tags",
        "evaluation",
    }

    if set(version.keys()) != required:
        return False

    if not isinstance(
        version["artifactDigest"],
        str,
    ):
        return False

    if not isinstance(
        version["tags"],
        dict,
    ):
        return False

    evaluation = version["evaluation"]

    if evaluation is not None:
        if not valid_evaluation_shape(
            evaluation
        ):
            return False

    return True


def evaluate_version(
    version,
    as_of,
    policy,
):
    codes = set()

    version_id = version.get("version")

    # Version itself must be canonical.
    if not canonical_version(version_id):
        codes.add("INVALID_VERSION")

    # Evaluation must exist.
    evaluation = version.get("evaluation")

    if evaluation is None:
        codes.add("MISSING_EVALUATION")
        return codes

    if not valid_evaluation_shape(evaluation):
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

    # --------------------------------------------------------
    # Numeric evidence
    # --------------------------------------------------------

    accuracy = evaluation["accuracy"]
    latency = evaluation["latencyMs"]
    size = evaluation["sizeBytes"]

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
        if float(size) < 0:
            codes.add("METRIC_RANGE")

        if not float(size).is_integer():
            codes.add("METRIC_RANGE")

        elif int(size) > SAFE_INT:
            codes.add("METRIC_RANGE")

    # --------------------------------------------------------
    # Evidence / lineage
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Aggregate gates
    # --------------------------------------------------------

    if (
        finite(accuracy)
        and 0 <= float(accuracy) <= 1
        and float(accuracy)
        < policy["accuracyFloor"]
    ):
        codes.add("ACCURACY_FLOOR")

    if (
        finite(latency)
        and float(latency)
        > policy["maxLatencyMs"]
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

    # --------------------------------------------------------
    # Required slices
    # --------------------------------------------------------

    slices = evaluation["slices"]

    if not isinstance(slices, dict):
        for name in policy[
            "requiredSlices"
        ]:
            codes.add(
                f"MISSING_SLICE:{name}"
            )
    else:
        for name, floor in policy[
            "requiredSlices"
        ].items():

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

            if float(value) < floor:
                codes.add(
                    f"SLICE_FLOOR:{name}"
                )

    return codes


def eligible(
    codes,
):
    return len(codes) == 0


def rank_key(version):
    evaluation = version["evaluation"]

    return (
        -float(evaluation["accuracy"]),
        float(evaluation["latencyMs"]),
        int(evaluation["sizeBytes"]),
        int(version["version"]),
    )


def make_response(
    action,
    champion,
    selected,
    eligible_versions,
    failed_gates,
    alias_mutation,
    evidence,
):
    return {
        "action": action,
        "championVersion": champion,
        "selectedVersion": selected,
        "eligibleVersions": eligible_versions,
        "failedGates": failed_gates,
        "aliasMutation": alias_mutation,
        "evidence": evidence,
    }


def invalid_input_response():
    return JSONResponse(
        {"error": "INVALID_INPUT"},
        status_code=400,
    )


@app.post("/promote")
async def promote(request: Request):

    try:
        body = await request.json()
    except Exception:
        return invalid_input_response()

    if not isinstance(body, dict):
        return invalid_input_response()

    required = {
        "asOf",
        "championVersion",
        "policy",
        "versions",
    }

    if set(body.keys()) != required:
        return invalid_input_response()

    # --------------------------------------------------------
    # Top-level input validation
    # --------------------------------------------------------

    if not isinstance(
        body["championVersion"],
        str,
    ):
        return invalid_input_response()

    if parse_time(body["asOf"]) is None:
        return invalid_input_response()

    if not valid_policy(
        body["policy"]
    ):
        return invalid_input_response()

    if not isinstance(
        body["versions"],
        list,
    ):
        return invalid_input_response()

    as_of = parse_time(body["asOf"])
    policy = body["policy"]
    champion = body["championVersion"]

    # --------------------------------------------------------
    # Duplicate/noncanonical versions
    # --------------------------------------------------------

    failed_gates = {}
    seen = set()
    valid_versions = []

    for version in body["versions"]:

        if not isinstance(version, dict):
            # There is no usable version ID.
            continue

        version_id = version.get(
            "version"
        )

        # Every occurrence of a duplicate or
        # noncanonical version is rejected.
        if not canonical_version(
            version_id
        ):
            if isinstance(
                version_id,
                str,
            ):
                failed_gates.setdefault(
                    version_id,
                    set(),
                ).add(
                    "INVALID_VERSION"
                )
            continue

        if version_id in seen:
            failed_gates.setdefault(
                version_id,
                set(),
            ).add(
                "DUPLICATE_VERSION"
            )
            continue

        seen.add(version_id)

        if not version_shape_valid(version):
            failed_gates.setdefault(
                version_id,
                set(),
            ).add(
                "INVALID_VERSION"
            )
            continue

        valid_versions.append(version)

    # --------------------------------------------------------
    # Evaluate each unique canonical version
    # --------------------------------------------------------

    eligible_versions_data = []

    for version in valid_versions:
        version_id = version["version"]

        codes = evaluate_version(
            version,
            as_of,
            policy,
        )

        if codes:
            failed_gates.setdefault(
                version_id,
                set(),
            ).update(codes)
        else:
            eligible_versions_data.append(
                version
            )

    # --------------------------------------------------------
    # Champion must be listed and eligible.
    # --------------------------------------------------------

    champion_version = None

    for version in eligible_versions_data:
        if (
            version["version"]
            == champion
        ):
            champion_version = version
            break

    # If champion evidence is invalid, block.
    if champion_version is None:
        return JSONResponse(
            make_response(
                "block",
                champion,
                None,
                sorted(
                    [
                        v["version"]
                        for v in eligible_versions_data
                    ],
                    key=lambda x: int(x),
                ),
                {
                    key: sorted_codes(value)
                    for key, value
                    in sorted(
                        failed_gates.items(),
                        key=lambda item: utf8(
                            item[0]
                        ),
                    )
                },
                None,
                None,
            )
        )

    # --------------------------------------------------------
    # Rank eligible versions.
    # --------------------------------------------------------

    ranked = sorted(
        eligible_versions_data,
        key=rank_key,
    )

    eligible_ids = [
        version["version"]
        for version in ranked
    ]

    best = ranked[0]

    # If the champion is not the best eligible version,
    # compare the best challenger to champion.
    champion_accuracy = float(
        champion_version[
            "evaluation"
        ]["accuracy"]
    )

    selected = champion_version
    action = "retain"
    alias_mutation = None

    if best["version"] != champion:

        challenger_accuracy = float(
            best["evaluation"][
                "accuracy"
            ]
        )

        improvement = round(
            challenger_accuracy
            - champion_accuracy,
            12,
        )

        if improvement >= float(
            policy["minImprovement"]
        ):
            action = "promote"
            selected = best
            alias_mutation = {
                "alias": "champion",
                "version": best["version"],
            }

            # Persist alias mutation.
            STATE["alias"] = "champion"
            STATE["version"] = best["version"]

    evidence = selected["evaluation"]

    return JSONResponse(
        make_response(
            action,
            champion,
            selected["version"],
            eligible_ids,
            {
                key: sorted_codes(value)
                for key, value
                in sorted(
                    failed_gates.items(),
                    key=lambda item: utf8(
                        item[0]
                    ),
                )
            },
            alias_mutation,
            evidence,
        )
    )
