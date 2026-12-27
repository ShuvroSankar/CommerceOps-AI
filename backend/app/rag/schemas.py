"""Output schemas for structured model calls.

These guide generation only. Python validators remain authoritative.
"""


def _object(**properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _array(items):
    return {"type": "array", "items": items}


def _non_empty_array(items):
    return {**_array(items), "minItems": 1}


def _enum(*values):
    return {"type": "string", "enum": list(values)}


_STRING = {"type": "string"}

REQUIREMENTS_SCHEMA = _object(
    requirements=_non_empty_array(_object(id=_STRING, requirement=_STRING))
)
POSITIVE_SELECTION_SCHEMA = _object(
    assessments=_non_empty_array(_object(id=_STRING, candidate_ids=_array(_STRING)))
)
NEGATIVE_SELECTION_SCHEMA = _object(
    assessments=_non_empty_array(_object(
        id=_STRING,
        classification=_enum("none", "not_specified", "contradicted"),
        candidate_ids=_array(_STRING),
    ))
)
COVERAGE_SCHEMA = _object(coverage=_enum("complete", "partial", "none"))
RELATIONSHIP_SCHEMA = _object(
    relationship=_enum(
        "contradicts", "qualifies", "compatible", "unrelated", "uncertain"
    )
)
