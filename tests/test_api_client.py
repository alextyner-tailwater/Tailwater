"""tailwater.Client with the HTTP layer mocked: credentials, caching, batching, retries, forwarded options."""
import io
import json
import os
import stat
import zipfile

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

import tailwater.client as C
from tailwater.api import Client, HamiltonianSource, resolve_hamiltonian_source, structure_key

from tb_toys import cubic_s


class FakeResponse:
    def __init__(self, status=200, content=b"", text=""):
        self.status_code, self._content, self.text = status, content, text
        self.ok = 200 <= status < 300

    def iter_content(self, chunk_size=8192):
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i:i + chunk_size]


def _zip_with_npz(extra=None):
    buf = io.BytesIO()
    hr = cubic_s()
    nb = io.BytesIO()
    np.savez(nb, num_wann=hr.num_wann, on_site=hr.on_site, rows=hr.rows, cols=hr.cols, Rs=hr.Rs, vals=hr.vals,
             cell=hr.cell, positions=hr.positions)
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("wannier90_hr.npz", nb.getvalue())
        z.writestr("meta.json", json.dumps(dict(active_projections=[dict(element="Po", slots=[0])])))
        for k, v in (extra or {}).items():
            z.writestr(k, v)
    return buf.getvalue()


class _Fake(list):
    script: list
    extra: dict


@pytest.fixture
def fake_api(monkeypatch):
    calls = _Fake()
    calls.script, calls.extra = [], {}

    def post(url, files=None, params=None, auth=None, timeout=None, stream=None):
        calls.append(dict(url=url, params=dict(params or {}), auth=auth))
        if calls.script:
            status = calls.script.pop(0)
            if status != 200:
                return FakeResponse(status, text=f"error {status}")
        return FakeResponse(200, _zip_with_npz(calls.extra))
    monkeypatch.setattr(C.requests, "post", post)
    monkeypatch.setattr("time.sleep", lambda s: None)
    return calls


def po(a=3.0, shift=0.0):
    return Structure(Lattice.cubic(a), ["Po"], [[shift, 0, 0]])


@pytest.fixture
def client(tmp_path):
    return Client(user="u", password="p", api_url="https://example.invalid", cache_dir=tmp_path / "cache",
                  verbose=False)


def test_model_registry():
    import tailwater as tw
    assert tw.DEFAULT_MODEL == "SANJUAN" and tw.list_models()[0].display == "Tailwater"
    for alias in ("SanJuan", "san juan", "SAN_JUAN", "V5"):
        assert tw.get_model(alias).name == "SANJUAN"
    assert tw.get_model().name == "SANJUAN"
    with pytest.raises(KeyError):
        tw.get_model("nope")
    from tailwater.models import model_name
    assert model_name("future-model") == "future-model"
    assert Client(user="u", password="p").model == "SANJUAN"
    assert tw.get_model("v4").name == "V4.0" and [m.name for m in tw.list_models()] == ["SANJUAN", "V4.0"]


def test_tw_api_call_always_sends_a_model(fake_api, tmp_path):
    """The server's default for requests WITHOUT ?model= stays V4.0 (old packages see no change), so this package
    must always name its model: None -> DEFAULT_MODEL (the current model); an explicit V4.0 is forwarded as is."""
    from tailwater import tw_api_call
    tw_api_call(po(), "u", "p", str(tmp_path / "a"), "po", api_url="https://example.invalid",
                output_format="sparse", save_cif=False)
    assert fake_api[-1]["params"]["model"] == "SANJUAN"
    tw_api_call(po(), "u", "p", str(tmp_path / "b"), "po", api_url="https://example.invalid",
                output_format="sparse", save_cif=False, model="V4.0")
    assert fake_api[-1]["params"]["model"] == "V4.0"


def test_compute_and_cache(fake_api, client, tmp_path):
    hr = client.compute(po(), workdir=tmp_path / "w")
    assert hr.num_wann == 1 and hr.basis == [dict(element="Po", slots=[0])]
    assert hr.meta["source"] == "api" and len(fake_api) == 1 and client.calls == 1
    assert (tmp_path / "w" / "wannier90_hr.npz").exists()
    client.compute(po())
    assert len(fake_api) == 1                                   # cache hit
    client.compute(po(shift=-1e-12))                            # round-off: same canonical structure
    assert len(fake_api) == 1
    client.compute(po(), use_cache=False)
    assert len(fake_api) == 2
    assert fake_api[0]["params"]["format"] == "sparse"


def test_options_change_the_key_and_are_forwarded(fake_api, client):
    k0 = client.key(po())
    assert client.key(po(), hop_threshold=-1.0) != k0 and client.key(po(), model="V4.1") != k0
    assert client.key(po(), model="San Juan") == k0                   # display name = the default identifier
    client.compute(po(), hop_threshold=-1.0, model="V4.1")
    assert fake_api[-1]["params"]["hop_threshold"] == -1.0 and fake_api[-1]["params"]["model"] == "V4.1"
    client.compute(po(3.7))
    assert fake_api[-1]["params"]["model"] == "SANJUAN"                # default model is always sent
    c2 = Client(user="u", password="p", api_url="https://example.invalid", cache_dir=client.cache_dir,
                verbose=False, return_long_range=True)
    fake_api.extra = {"lr_heads.npz": b"x"}
    h = c2.compute(po(a=3.1))
    assert fake_api[-1]["params"]["return_long_range"] == "true"
    assert h.meta["long_range_latents"].endswith("lr_heads.npz")


def test_cost_and_compute_many(fake_api, client):
    sts = [po(3.0), po(3.1), po(3.0), po(3.2)]
    c = client.cost(sts)
    assert c == dict(total=4, unique=3, cached=0, new=3)
    out = client.compute_many(sts, max_workers=1)
    assert len(out) == 4 and all(h.num_wann == 1 for h in out)
    assert len(fake_api) == 3                                    # duplicate structure served from the cache
    assert out[0].meta["key"] == out[2].meta["key"] != out[1].meta["key"]
    assert client.cost(sts)["new"] == 0


def test_retry_then_success_and_no_retry_on_auth(fake_api, client):
    fake_api.script = [503, 200]
    client.compute(po(3.3))
    assert len(fake_api) == 2
    fake_api.script = [401]
    with pytest.raises(PermissionError):
        client.compute(po(3.4))
    fake_api.script = [402]
    with pytest.raises(RuntimeError):
        client.compute(po(3.5))
    out = client.compute_many([po(3.6)], raise_on_error=False)
    assert out[0].num_wann == 1


def test_credentials_env_and_file(monkeypatch, tmp_path):
    monkeypatch.setenv("TAILWATER_USER", "envu")
    monkeypatch.setenv("TAILWATER_PASSWORD", "envp")
    c = Client(cache_dir=tmp_path)
    assert c.user == "envu" and c.password == "envp"
    monkeypatch.delenv("TAILWATER_USER")
    monkeypatch.delenv("TAILWATER_PASSWORD")
    p = Client.save_credentials("fu", "fp", api_url="https://x.invalid", path=tmp_path / "cred.json")
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    monkeypatch.setattr("tailwater.api._CONFIG_PATHS", (tmp_path / "cred.json",))
    c2 = Client(cache_dir=tmp_path)
    assert (c2.user, c2.password, c2.api_url) == ("fu", "fp", "https://x.invalid")
    c3 = Client(user=None, password=None, cache_dir=tmp_path)
    c3.user = None
    with pytest.raises(PermissionError):
        c3.compute(po(4.0))


def test_structure_key_stable():
    assert structure_key(po()) == structure_key(po(shift=1e-12)) != structure_key(po(3.01))


def test_hamiltonian_source_adapters(fake_api, client):
    s = resolve_hamiltonian_source(client)
    assert isinstance(s, HamiltonianSource) and s(po()).num_wann == 1
    f = resolve_hamiltonian_source(lambda st: cubic_s())
    assert f.many([po(), po()])[1].num_wann == 1 and f.cost([po()])["new"] == 0
    with pytest.raises(TypeError):
        resolve_hamiltonian_source(42)


def test_compute_many_computes_duplicates_once(fake_api, client):
    n0 = len(fake_api)
    out = client.compute_many([po(3.9), po(3.9), po(3.9 + 1e-12)], max_workers=3)
    assert len(fake_api) - n0 == 1 and out[0] is out[1] is out[2]


def test_unknown_model_error_is_clear(fake_api, client, monkeypatch):
    def post(*a, **k):
        return FakeResponse(400, text='{"detail":"Unknown model version \'SANJUAN\'"}')
    monkeypatch.setattr(C.requests, "post", post)
    with pytest.raises(ValueError, match="does not serve the model 'Tailwater'"):
        client.compute(po(4.1))
