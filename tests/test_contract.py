import glob, json
import pytest
from jsonschema import validate
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
SCHEMA = json.load(open("docs/response.schema.json"))


def _post(path, **form):
    return client.post("/v1/analyze", files={"image": ("x.jpg", open(path, "rb").read(), "image/jpeg")}, data=form)


@pytest.mark.needs_photos
def test_responses_match_schema():
    for p in sorted(glob.glob("data/raw/*.jpg"))[:6]:
        r = _post(p, photo_type="thumb", coin="500")
        assert r.status_code == 200
        validate(r.json(), SCHEMA)


def test_openapi_lists_contract_endpoint():
    j = client.get("/openapi.json").json()
    assert "/v1/analyze" in j["paths"]
    props = j["components"]["schemas"]["Body_analyze_v1_analyze_post"]["properties"]
    assert {"image", "coin", "nail_width_px", "coin_diameter_px"} <= set(props)
