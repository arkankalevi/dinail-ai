"""Skema respons POST /v1/analyze (kontrak dari Hima dan FS; field tambahan ditandai opsional)."""
from typing import Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

API_VERSION = "2.1"


class CheckItem(BaseModel):
    passed: bool = Field(..., alias="pass")
    model_config = ConfigDict(populate_by_name=True)


class Quality(BaseModel):
    pass_: bool = Field(..., alias="pass", description="true = foto lulus; false = tampilkan `reasons` apa adanya ke customer")
    reasons: List[str] = Field(..., description="pesan alasan penolakan beserta saran perbaikan (siap ditampilkan)")
    codes: List[str] = Field(default_factory=list, description="kode alasan (tambahan): BLURRY, TILTED, NO_REFERENCE, NOT_A_HAND, "
                             "NAILS_NOT_VISIBLE, NAIL_CUT_OFF, THUMB_NOT_VISIBLE, THUMB_TOO_MANY, FOUR_FINGERS_INCOMPLETE")
    metrik: Dict[str, float | int | str | None] = Field(default_factory=dict)
    checks: Dict[str, Dict[str, float | int | bool | str | None]] = Field(
        default_factory=dict, description="status per pemeriksaan (tambahan): blur, tilt, coin, hand, nails; tiap item punya `pass`")
    model_config = ConfigDict(populate_by_name=True)


class CoinAlternative(BaseModel):
    type: str
    diameter_mm: float
    note: Optional[str] = None


class Coin(BaseModel):
    found: bool
    center_px: Optional[List[float]] = Field(None, description="[x, y] pada koordinat gambar asli")
    radius_px: Optional[float] = None
    diameter_px: Optional[float] = None
    score: Optional[float] = Field(None, description="keyakinan deteksi 0..1")
    type: Optional[str] = Field(None, description="jenis koin yang dipilih customer (50|100|200|500|1000)")
    diameter_mm: Optional[float] = Field(None, description="diameter resmi jenis koin tersebut")
    alternatives: List[CoinAlternative] = Field(default_factory=list)
    source: Optional[str] = Field(None, description="auto | manual (tambahan)")


class Suggestion(BaseModel):
    size: Optional[str] = Field(None, description="selalu null sampai tabel konversi pemilik terisi; jangan menebak")
    note: Optional[str] = None


class Nail(BaseModel):
    width_px: Optional[float] = None
    width_mm: Optional[float] = None
    suggestion: Suggestion


class AnalyzeResponse(BaseModel):
    ok: bool
    quality: Quality
    coin: Coin
    scale_px_per_mm: Optional[float] = None
    nail: Nail
    warnings: List[str] = Field(default_factory=list)
    elapsed_ms: int
    api_version: str = API_VERSION
    photo_type: Optional[str] = Field(None, description="thumb | four_fingers (tambahan)")
