"""Dynamic SQL and domain ground-truth oracle backed by live PostgreSQL data."""

from typing import Any

from sqlalchemy.orm import Session

from app.domain.models import PropertyType, ScoringProfile, SuburbMetricsInput
from app.domain.scoring import DEFAULT_MAX_COMMUTE_MINS, score_suburb
from app.repositories.suburb_repo import SuburbRepository
from eval.metrics import ExpectedGroundTruth, SuburbSnapshot


def load_suburb_snapshots(session: Session) -> dict[str, SuburbSnapshot]:
    """Load all suburbs with rents keyed by PropertyType for exact card grounding checks."""
    repo = SuburbRepository(session)
    rents_map: dict[str, dict[str, int | None]] = {}
    base_rows = repo.search_suburbs(property_type=PropertyType.ONE_BR_FLAT, limit=100)

    for prop_type in PropertyType:
        for row in repo.search_suburbs(property_type=prop_type, limit=100):
            rents_map.setdefault(row.slug, {})[prop_type.value] = row.median_weekly_rent

    snapshots: dict[str, SuburbSnapshot] = {}
    for row in base_rows:
        snapshots[row.slug] = SuburbSnapshot(
            slug=row.slug,
            name=row.name,
            postcode=row.postcode,
            cbd_commute_mins=row.cbd_commute_mins,
            crime_rate_per_100k=row.crime_rate_per_100k,
            rents_by_property_type=rents_map.get(row.slug, {}),
        )
    return snapshots


def compute_ground_truth(
    session: Session,
    spec: dict[str, Any],
    *,
    default_profile: ScoringProfile,
    default_property_type: PropertyType,
) -> ExpectedGroundTruth:
    """Compute live SQL/domain ground truth for one benchmark case."""
    repo = SuburbRepository(session)
    kind = str(spec["kind"])

    if kind in {"sql_filter", "no_match"}:
        prop_type = PropertyType(str(spec.get("property_type", default_property_type.value)))
        rows = repo.search_suburbs(
            property_type=prop_type,
            max_weekly_rent=spec.get("max_weekly_rent"),
            max_commute_mins=spec.get("max_commute_mins"),
            max_crime_rate_per_100k=spec.get("max_crime_rate_per_100k"),
            region=spec.get("region"),
            require_rail_or_tram=bool(spec.get("require_rail_or_tram", False)),
            limit=100,
        )
        slugs = frozenset(r.slug for r in rows)
        return ExpectedGroundTruth(
            kind=kind,
            allowed_slugs=slugs,
            expect_empty=(kind == "no_match"),
        )

    if kind == "suburb_lookup":
        target = str(spec["suburb"])
        prop_type = PropertyType(str(spec.get("property_type", default_property_type.value)))
        row = repo.find_suburb_with_latest_metrics(target, property_type=prop_type)
        if row is None:
            raise ValueError(f"Ground truth suburb not found in DB: {target!r}")
        return ExpectedGroundTruth(
            kind=kind,
            required_slugs=frozenset({row.slug}),
            allowed_slugs=frozenset({row.slug}),
        )

    if kind == "error_recovery":
        invalid_name = str(spec["invalid_suburb"])
        valid_name = str(spec["recovery_suburb"])
        prop_type = PropertyType(str(spec.get("property_type", default_property_type.value)))
        if repo.find_suburb_with_latest_metrics(invalid_name, property_type=prop_type) is not None:
            raise ValueError(f"Expected invalid suburb {invalid_name!r} to be absent from DB.")
        row = repo.find_suburb_with_latest_metrics(valid_name, property_type=prop_type)
        if row is None:
            raise ValueError(f"Recovery suburb not found in DB: {valid_name!r}")
        return ExpectedGroundTruth(
            kind=kind,
            required_slugs=frozenset({row.slug}),
            allowed_slugs=frozenset({row.slug}),
            require_error_recovery=True,
        )

    if kind == "compare_winner":
        suburb_names = [str(s) for s in spec["suburbs"]]
        prop_type = PropertyType(str(spec.get("property_type", default_property_type.value)))
        profile = ScoringProfile(str(spec.get("profile", default_profile.value)))
        target_rent = spec.get("target_weekly_rent")
        max_commute = int(spec.get("max_commute_mins", DEFAULT_MAX_COMMUTE_MINS))

        scores: dict[str, float] = {}
        for name in suburb_names:
            row = repo.find_suburb_with_latest_metrics(name, property_type=prop_type)
            if row is None or row.median_weekly_rent is None or row.crime_rate_per_100k is None:
                raise ValueError(f"Suburb {name!r} missing metrics for compare_winner oracle.")
            result = score_suburb(
                SuburbMetricsInput(
                    suburb_name=row.name,
                    median_weekly_rent=row.median_weekly_rent,
                    crime_rate_per_100k=row.crime_rate_per_100k,
                    cbd_commute_mins=row.cbd_commute_mins,
                    transit_modes=row.transit_modes,
                ),
                profile=profile,
                target_weekly_rent=target_rent,
                max_commute_mins=max_commute,
            )
            scores[row.slug] = result.overall

        best_score = max(scores.values())
        top_slugs = frozenset(slug for slug, sc in scores.items() if sc == best_score)
        return ExpectedGroundTruth(
            kind=kind,
            required_slugs=frozenset(scores.keys()),
            allowed_slugs=frozenset(scores.keys()),
            top_slugs=top_slugs,
        )

    if kind == "rag_keywords":
        # Non-circular keyword oracle over SuburbSearchRow.description.
        keywords = [str(k).lower() for k in spec["keywords"]]
        prop_type = PropertyType(str(spec.get("property_type", default_property_type.value)))
        all_rows = repo.search_suburbs(property_type=prop_type, limit=100)
        matched_slugs = frozenset(
            row.slug
            for row in all_rows
            if any(kw in f"{row.name} {row.region} {row.description}".lower() for kw in keywords)
        )

        hard_filter_slugs: frozenset[str] | None = None
        hard_filter = spec.get("hard_filter")
        if isinstance(hard_filter, dict):
            filtered_rows = repo.search_suburbs(
                property_type=PropertyType(str(hard_filter.get("property_type", prop_type.value))),
                max_weekly_rent=hard_filter.get("max_weekly_rent"),
                max_commute_mins=hard_filter.get("max_commute_mins"),
                max_crime_rate_per_100k=hard_filter.get("max_crime_rate_per_100k"),
                region=hard_filter.get("region"),
                require_rail_or_tram=bool(hard_filter.get("require_rail_or_tram", False)),
                limit=100,
            )
            hard_filter_slugs = frozenset(r.slug for r in filtered_rows)
            if not (matched_slugs & hard_filter_slugs):
                raise ValueError(
                    f"Compound rag_keywords oracle produced empty intersection for {keywords!r}"
                )

        return ExpectedGroundTruth(
            kind=kind,
            allowed_slugs=matched_slugs,
            hard_filter_slugs=hard_filter_slugs,
        )

    raise ValueError(f"Unsupported ground_truth_spec kind: {kind!r}")
