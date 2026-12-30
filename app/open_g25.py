"""Official openG25 backend with a separate K36 fallback."""

from functools import lru_cache
from threading import Lock
from zipfile import BadZipFile
import zlib
import logging

from fastapi import HTTPException

from app import k36_g25
from app.k36_g25 import validated_g25_coords

# The WebAssembly projector uses mutable scratch memory shared across calls.
_projection_lock = Lock()
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _projector():
    try:
        try:
            from vendor.openg25_beta8.openg25 import Projector
        except ModuleNotFoundError as exc:
            if exc.name not in {"vendor", "vendor.openg25_beta8", "vendor.openg25_beta8.openg25"}:
                raise
            from openg25 import Projector

        return Projector()
    except Exception as exc:
        raise HTTPException(503, "openG25 unavailable. Check the model installation and runtime.") from exc


def _project(path, sample_name, progress):
    if progress:
        progress.set(5, "loading_openg25")
    with _projection_lock:
        projector = _projector()
        if progress:
            progress.set(25, "projecting_openg25")
        try:
            result = projector.project(path)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (BadZipFile, EOFError, OSError, zlib.error, RuntimeError) as exc:
            raise HTTPException(422, "Could not read the DNA file or archive.") from exc

    coords = validated_g25_coords(result.coordinates, digits=7)
    csv = ",".join(f"{value:.7f}" for value in coords)
    payload = {
        "status": "success",
        "engine": "openg25",
        "profile": result.profile,
        "core_snps": result.native,
        "g25_coordinates": coords,
        "g25_unscaled": validated_g25_coords(result.unscaled, digits=8),
        "g25_coords_csv": csv,
        "vahaduo_format": f"{sample_name},{csv}",
        "note": "Scaled openG25 estimate from raw genotypes.",
    }
    return payload


def convert(path, sample_name, vendor, progress=None):
    try:
        try:
            payload = _project(path, sample_name, progress)
        except HTTPException as exc:
            # LivingDNA can fail the diploid check. Preserve the original warning
            # on fallback, but never retry malformed archives or conflicting calls.
            if exc.status_code == 422 and not exc.detail.startswith(
                ("Too few matching markers.", "Unstable projection.", "Unusual heterozygosity.")
            ):
                raise
            if not k36_g25.builtin_raw_to_k36_available():
                raise
            logger.warning("Using K36 fallback after openG25 status %s", exc.status_code)
            if progress:
                progress.bump(25, "falling_back_to_k36")
            try:
                results = k36_g25.run_builtin_raw_to_k36(path, vendor, progress=progress)
            except HTTPException as fallback_error:
                if exc.status_code == 503:
                    raise exc from fallback_error
                raise HTTPException(422, "Insufficient usable markers for openG25 or K36. Check the raw file and vendor.") from fallback_error
            payload = k36_g25.g25_response_dict(results, sample_name)
            payload.update(engine="k36", fallback_from="openg25", fallback_reason=exc.detail)

        if progress:
            progress.complete(payload)
        return payload
    except HTTPException as exc:
        if progress is None:
            raise
        progress.fail(exc.detail)
    except Exception:
        if progress is None:
            raise
        progress.fail("G25 conversion failed.")
