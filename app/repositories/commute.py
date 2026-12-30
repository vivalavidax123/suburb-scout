"""CBD public-transport commute providers (baseline DB + optional PTV v3 API)."""

import hashlib
import hmac
import json
import urllib.error
import urllib.request

from app.domain.agent import CommuteEstimate, SuburbSearchRow

_PTV_BASE_URL = "https://timetableapi.ptv.vic.gov.au"


class BaselineCommuteProvider:
    """Returns deterministic weekday peak CBD commute estimates from the suburb database."""

    def get_cbd_commute(self, suburb: SuburbSearchRow) -> CommuteEstimate:
        modes = ", ".join(suburb.transit_modes) if suburb.transit_modes else "unknown"
        return CommuteEstimate(
            suburb_name=suburb.name,
            cbd_commute_mins=suburb.cbd_commute_mins,
            transit_modes=suburb.transit_modes,
            source="baseline_db",
            note=(
                f"Typical weekday peak public-transport commute to Melbourne CBD is "
                f"~{suburb.cbd_commute_mins} min ({suburb.cbd_distance_km:.1f} km, modes: {modes})."
            ),
        )


def sign_ptv_request_path(request_path: str, *, dev_id: str, api_key: str) -> str:
    """Sign a PTV Timetable API v3 path with HMAC-SHA1 per PTV developer docs."""
    separator = "&" if "?" in request_path else "?"
    unsigned = f"{request_path}{separator}devid={dev_id}"
    signature = (
        hmac.new(api_key.encode("utf-8"), unsigned.encode("utf-8"), hashlib.sha1)
        .hexdigest()
        .upper()
    )
    return f"{_PTV_BASE_URL}{unsigned}&signature={signature}"


class PtvCommuteProvider:
    """Optional PTV Timetable API v3 stop lookup with automatic fallback to baseline DB."""

    def __init__(
        self,
        *,
        dev_id: str | None,
        api_key: str | None,
        timeout_secs: float = 4.0,
    ) -> None:
        self._dev_id = (dev_id or "").strip() or None
        self._api_key = (api_key or "").strip() or None
        self._timeout_secs = timeout_secs
        self._fallback = BaselineCommuteProvider()

    def get_cbd_commute(self, suburb: SuburbSearchRow) -> CommuteEstimate:
        if not self._dev_id or not self._api_key:
            return self._fallback.get_cbd_commute(suburb)

        path = (
            f"/v3/stops/location/{suburb.latitude},{suburb.longitude}"
            "?route_types=0&route_types=1&max_results=3&max_distance=1500"
        )
        url = sign_ptv_request_path(path, dev_id=self._dev_id, api_key=self._api_key)
        try:
            with urllib.request.urlopen(url, timeout=self._timeout_secs) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return self._fallback.get_cbd_commute(suburb)

        stops = payload.get("stops", []) if isinstance(payload, dict) else []
        stop_names = [
            str(stop["stop_name"]).strip()
            for stop in stops
            if isinstance(stop, dict) and stop.get("stop_name")
        ]
        if not stop_names:
            return self._fallback.get_cbd_commute(suburb)

        return CommuteEstimate(
            suburb_name=suburb.name,
            cbd_commute_mins=suburb.cbd_commute_mins,
            transit_modes=suburb.transit_modes,
            source="ptv_v3+baseline",
            note=(
                f"~{suburb.cbd_commute_mins} min weekday peak to CBD; "
                f"nearby PTV rail/tram stops: {', '.join(stop_names[:3])}."
            ),
        )
