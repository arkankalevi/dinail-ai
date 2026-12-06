from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_index_served():
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert 'id="form"' in r.text and 'type="file"' in r.text and "/v1/analyze" in r.text


def test_two_photo_types_present():
    html = client.get("/").text
    assert 'value="thumb"' in html and 'value="four_fingers"' in html and "Jempol" in html and "Empat jari" in html


def test_no_external_resources():
    html = client.get("/").text
    assert "http://" not in html and "https://" not in html
