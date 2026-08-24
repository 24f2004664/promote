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
        return 0 < int(value) <= SAFE_INT
    except Exception:
        return False


def parse_time(value):
    if not isinstance(value, str):
        return None

    m = TIME_RE.fullmatch(value)

    if m is None:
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

    microsecond = (
        0
        if fraction is None
        else int(fraction.ljust(3, "0")) * 1000
    )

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

    if not required.issubset(policy.keys()):
        return False

    if (
        not isinstance(policy["datasetDigest"], str)
        or not policy["datasetDigest"]
    ):
        return False

    if (
        not isinstance(policy["schemaDigest"], str)
        or not policy["schemaDigest"]
    ):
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

    for name, floor in policy[
        "requiredSlices"
    ].items():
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


def gate_version(version, as_of, policy):
    codes = set()

    if not isinstance(version, dict):
        return codes

    version_id = version.get("version")

    if not canonical_version(version_id):
        if isinstance(version_id, str):
            codes.add("INVALID_VERSION")
        return codes

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    if "evaluation" not in version:
        codes.add("MISSING_EVALUATION")
        return codes

    evaluation = version["evaluation"]

    if not isinstance(evaluation, dict):
        codes.add("MISSING_EVALUATION")
        return codes

    required_eval = {
        "createdAt",
        "artifactDigest",
        "datasetDigest",
        "schemaDigest",
        "accuracy",
        "latencyMs",
        "sizeBytes",
        "slices",
    }

    if not required_eval.issubset(
        evaluation.keys()
    ):
        codes.add("MISSING_EVALUATION")
        return codes

    # --------------------------------------------------------
    # Timestamp
    # --------------------------------------------------------

    created = parse_time(
        evaluation["createdAt"]
    )

    if created is None:
        codes.add("INVALID_TIMESTAMP")
    elif created > as_of:
        codes.add("FUTURE_EVALUATION")
    else:
        age = (
            as_of - created
        ).total_seconds()

        if age > policy["maxAgeSeconds"]:
            codes.add("STALE_EVALUATION")

    # --------------------------------------------------------
    # Metrics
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
        if (
            float(size) < 0
            or not float(size).is_integer()
            or int(size) > SAFE_INT
        ):
            codes.add("METRIC_RANGE")

    # --------------------------------------------------------
    # Lineage
    # --------------------------------------------------------

    artifact = version.get("artifactDigest")

    if (
        not isinstance(artifact, str)
        or evaluation.get("artifactDigest") != artifact
    ):
        codes.add("ARTIFACT_MISMATCH")

    if (
        evaluation.get("datasetDigest")
        != policy["datasetDigest"]
    ):
        codes.add("DATASET_MISMATCH")

    if (
        evaluation.get("schemaDigest")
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

    # --------------------------------------------------------
    # Required slices
    # --------------------------------------------------------

    slices = evaluation.get("slices")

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

            if float(value) < float(floor):
                codes.add(
                    f"SLICE_FLOOR:{name}"
                )

    return codes


def rank_key(version):
    e = version["evaluation"]

    return (
        -float(e["accuracy"]),
        float(e["latencyMs"]),
        int(e["sizeBytes"]),
        int(version["version"]),
    )


def failed_output(failed):
    return {
        version: sorted_codes(codes)
        for version, codes in sorted(
            failed.items(),
            key=lambda x: utf8(x[0]),
        )
    }


@app.post("/promote")
async def promote(request: Request):

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            {"error": "INVALID_INPUT"},
            status_code=400,
        )

    if not isinstance(body, dict):
        return JSONResponse(
            {"error": "INVALID_INPUT"},
            status_code=400,
        )

    # Explicitly specified INVALID_INPUT cases.
    if "policy" not in body:
        return JSONResponse(
            {"error": "INVALID_INPUT"},
            status_code=400,
        )

    if not isinstance(
        body.get("versions"),
        list,
    ):
        return JSONResponse(
            {"error": "INVALID_INPUT"},
            status_code=400,
        )

    if not isinstance(
        body.get("championVersion"),
        str,
    ):
        return JSONResponse(
            {"error": "INVALID_INPUT"},
            status_code=400,
        )

    if "asOf" not in body:
        return JSONResponse(
            {"error": "INVALID_INPUT"},
            status_code=400,
        )

    as_of = parse_time(body["asOf"])

    if as_of is None:
        return JSONResponse(
            {"error": "INVALID_INPUT"},
            status_code=400,
        )

    policy = body["policy"]

    if not valid_policy(policy):
        return JSONResponse(
            {"error": "INVALID_INPUT"},
            status_code=400,
        )

    champion = body["championVersion"]

    # --------------------------------------------------------
    # Exact replay
    # --------------------------------------------------------

    fingerprint = compact(body)

    if fingerprint in REPLAYS:
        return JSONResponse(
            REPLAYS[fingerprint]
        )

    # --------------------------------------------------------
    # Version processing
    # --------------------------------------------------------

    failed = {}
    seen = set()
    valid_versions = []

    for version in body["versions"]:

        if not isinstance(version, dict):
            continue

        version_id = version.get("version")

        # Every noncanonical occurrence is rejected.
        if not canonical_version(version_id):
            if isinstance(version_id, str):
                failed.setdefault(
                    version_id,
                    set(),
                ).add(
                    "INVALID_VERSION"
                )
            continue

        # Every duplicate occurrence is rejected.
        if version_id in seen:
            failed.setdefault(
                version_id,
                set(),
            ).add(
                "DUPLICATE_VERSION"
            )
            continue

        seen.add(version_id)

        valid_versions.append(version)

    # --------------------------------------------------------
    # Evidence gates
    # --------------------------------------------------------

    eligible = []

    for version in valid_versions:

        codes = gate_version(
            version,
            as_of,
            policy,
        )

        if codes:
            failed.setdefault(
                version["version"],
                set(),
            ).update(codes)
        else:
            eligible.append(version)

    # --------------------------------------------------------
    # Rank eligible versions
    # --------------------------------------------------------

    ranked = sorted(
        eligible,
        key=rank_key,
    )

    eligible_ids = [
        v["version"]
        for v in ranked
    ]

    champion_obj = None

    for version in eligible:
        if version["version"] == champion:
            champion_obj = version
            break

    # Invalid champion evidence => block.
    if champion_obj is None:

        response = {
            "action": "block",
            "championVersion": champion,
            "selectedVersion": None,
            "eligibleVersions": eligible_ids,
            "failedGates": failed_output(
                failed
            ),
            "aliasMutation": None,
            "evidence": None,
        }

        REPLAYS[fingerprint] = response

        return JSONResponse(response)

    # --------------------------------------------------------
    # Selection
    # --------------------------------------------------------

    selected = champion_obj
    action = "retain"
    alias_mutation = None

    # Best eligible candidate is the ranked winner.
    best = ranked[0]

    if best["version"] != champion:

        champion_accuracy = float(
            champion_obj["evaluation"][
                "accuracy"
            ]
        )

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
            selected = best
            action = "promote"

            alias_mutation = {
                "alias": "champion",
                "version": best["version"],
            }

    response = {
        "action": action,
        "championVersion": champion,
        "selectedVersion": selected["version"],
        "eligibleVersions": eligible_ids,
        "failedGates": failed_output(
            failed
        ),
        "aliasMutation": alias_mutation,
        "evidence": selected["evaluation"],
    }

    REPLAYS[fingerprint] = response

    return JSONResponse(response)
