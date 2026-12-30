"""atse-local CLI: store, catalog, downloads (local HTTP server), model folders, plans.
CPU only: no model is loaded on a GPU."""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import threading

import pytest

from atse_local import catalog as K
from atse_local import cli, download, hw, store


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ATSE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("ATSE_MODELS_DIR", raising=False)     # 0.1.5 folders: the user's own settings stay out
    return tmp_path / "home"


def test_refs_and_store(tmp_path):
    assert store.parse_ref("Qwen3-8B:b4") == ("qwen3-8b", "b4")
    assert store.parse_ref("tiny") == ("tiny", None)
    # the Hugging Face repo id (the Hub's "Use this model" snippet), plain or as a link
    for hub in ("atse-ai/qwen3.6-35b-a3b-atse", "https://huggingface.co/atse-ai/qwen3.6-35b-a3b-atse/", "hf.co/atse-ai/Qwen3.6-35B-A3B-atse"):
        assert store.parse_ref(hub) == ("qwen3.6-35b-a3b", None), hub
    assert store.parse_ref("atse-ai/qwen3.6-35b-a3b-atse:quality") == ("qwen3.6-35b-a3b", "quality")
    for bad in ("../x", "a/b:c", "x:..", "", "../b-atse", "a/b/c-atse", "atse-ai/x-atse:.."):
        with pytest.raises(ValueError):
            store.parse_ref(bad)
    for q in ("b4", "int8"):
        p = store.model_path("m", q)
        os.makedirs(os.path.dirname(p))
        open(p, "wb").write(b"x" * 10)
        store.write_meta("m", q, {"kind": "test"})
    assert [f"{m['name']}:{m['quant']}" for m in store.installed()] == ["m:b4", "m:int8"]
    with pytest.raises(SystemExit):
        store.resolve("m")                      # two quants: must say which
    assert store.resolve("m:b4").endswith("model.atse")
    with pytest.raises(SystemExit):
        store.resolve("other")
    assert store.remove("m:int8") == ["m:int8"]
    assert store.resolve("m").endswith(os.path.join("b4", "model.atse"))
    assert store.remove("m") == ["m:b4"] and store.installed() == []


def test_catalog():
    cat = K.load()
    assert any(r["ref"] == "qwen3-8b:b4" for r in K.rows(cat))
    bad = {"models": [{"name": "x", "title": "X", "published": True, "quants": {"q": {"repo": "a/b"}}}]}
    with pytest.raises(ValueError):
        K.validate(bad)
    with pytest.raises(SystemExit):
        K.find(cat, "nope", None)
    m, q, e = K.find(cat, "qwen3-8b", None)
    assert q == "b4" and e["file"].endswith(".atse")




def test_catalog_pick_by_vram_and_ram():
    """Whole-in-VRAM files first (no CPU round trips), then files that fit split across VRAM + RAM (MoE, X5); dense
    files need min VRAM only; nothing fits -> the smallest, flagged."""
    m = {"name": "moe", "title": "MoE", "quants": {
        "quality": {"approx_mib": 18300, "gpu_mib": 18400, "min_vram_mib": 4608, "split": True},
        "balanced": {"approx_mib": 15180, "gpu_mib": 15041, "min_vram_mib": 4608, "split": True},
        "small": {"approx_mib": 14481, "gpu_mib": 14343, "min_vram_mib": 4608, "split": True}}}
    assert K.pick(m, 23000, 30000) == ("quality", True)      # 24 GB GPU: everything in VRAM
    assert K.pick(m, 15500, 30000) == ("balanced", True)     # 16 GB GPU: the best file that fits wholly
    assert K.pick(m, 14800, 30000) == ("small", True)        # 16 GB GPU, busy desktop
    assert K.pick(m, 11000, 30000) == ("quality", True)      # 12 GB GPU + 32 GB RAM: split, best answers
    assert K.pick(m, 5800, 16000) == ("quality", True)        # 6 GB GPU + 16 GB free RAM (a 24-32 GB PC)
    assert K.pick(m, 5800, 12000) == ("small", True)          # 6 GB GPU + a 16 GB-RAM PC (~12 GB free)
    assert K.pick(m, 5800, 9000) == ("small", False)          # not enough together
    assert K.pick(m, 4000, 64000) == ("small", False)         # under the VRAM floor
    assert K.pick(m, None, 64000) == ("small", False)         # no GPU
    d = {"name": "d", "title": "D", "quants": {"b4": {"bytes": 5 << 30, "min_vram_mib": 6144}}}
    assert K.pick(d, 8000, 0) == ("b4", True) and K.pick(d, 4000, 99999) == ("b4", False)
    cat = K.load()
    q = next(x for x in cat["models"] if x["name"] == "qwen3.6-35b-a3b")
    # 0.1.4: only the Quality file is published (balanced / small were never built for release)
    assert q.get("published") and list(q["quants"]) == ["summa"] and q["quants"]["summa"]["split"]


def test_nvidia_smi_parse_and_device():
    g = hw.parse_nvidia_smi("0, NVIDIA GeForce RTX 5070 Ti, 16303, 13000, 12.0\n1, GTX 1660 Ti, 6144, 5900, 7.5\n")
    assert [x["free_mib"] for x in g] == [13000, 5900]
    rep = {"gpus": g, "backends": {"cuda": True, "portable": False, "cpu": True}, "ram": {"free_mib": 1}}
    assert cli.best_device(rep) == ("cuda", 0, 13000)
    rep2 = {"gpus": [], "backends": {"cuda": False, "portable": True, "cpu": True}, "ram": {"free_mib": 1}}
    assert cli.best_device(rep2)[0] == "portable"
    a = cli.build_parser().parse_args(["run", "x.atse", "--context", "8192"])
    assert cli.run_command("x.atse", a, rep)[1:5] == ["-m", "atse", "chat", "x.atse"]
    with pytest.raises(SystemExit):
        cli.run_command("x.atse", a, {"gpus": [], "backends": {"cuda": False, "portable": False, "cpu": True},
                                      "ram": {"free_mib": 1}})


def _two_gpu_rep(link1: float | None = 1.0, free1: int = 5900) -> dict:
    g = hw.parse_nvidia_smi(f"0, NVIDIA GeForce RTX 5070 Ti, 16303, 15000, 12.0, 5, 16\n"
                            f"1, GTX 1660 Ti, 6144, {free1}, 7.5, 3, 1\n")
    if link1 is None:
        g[1]["link_gbs"] = None
    elif link1 != 1.0:
        g[1]["link_gbs"] = link1
    return {"gpus": g, "backends": {"cuda": True, "portable": False, "cpu": True},
            "ram": {"free_mib": 24000}, "cpu": {"expert_threads": 11}}


def _moe_facts(size_mib: int = 21675) -> dict:
    return {"embed_mib": 970, "path": "x.atse", "size_mib": size_mib, "layers": 40, "kv_layers": 10, "kv_heads": 2,
            "head_dim": 256, "native_context": 262144, "moe": True, "experts": 256}


def test_multi_gpu_plan():
    from atse_local import plan as P
    # the PCIe link from nvidia-smi: gen 3 x1 ~1 GB/s, gen 5 x16 ~63 GB/s
    rep = _two_gpu_rep()
    assert rep["gpus"][1]["link_gbs"] == 1.0 and rep["gpus"][0]["link_gbs"] == 63.0
    assert P.parse_gpus(None) is None and P.parse_gpus("auto") is None and P.parse_gpus("1,0") == [1, 0]
    for bad in ("0,0", "x", "-1"):
        with pytest.raises(ValueError):
            P.parse_gpus(bad)
    # a MoE split between GPU 0 and RAM: auto puts a second GPU on a fast link to work as the overflow for experts
    p = P.fit_gpus(_moe_facts(), _two_gpu_rep(link1=15.8))
    assert p["placement"] == "split" and p["device"] == 0
    assert p["gpu_mode"] == "overflow" and p["peer"] == 1
    assert "GPU 1" in p["gpu_why"] and any("overflow" in n for n in p["notes"])
    # PCIe 3 x1 (measured 12-16: slower than the CPU): auto leaves it out and says why; an explicit overflow uses it
    p = P.fit_gpus(_moe_facts(), rep)
    assert p["gpu_mode"] == "single" and p["peer"] is None
    assert any("too slow for automatic use" in n for n in p["notes"])
    p = P.fit_gpus(_moe_facts(), rep, mode="overflow")
    assert p["gpu_mode"] == "overflow" and p["peer"] == 1
    assert any("slow PCIe link" in n for n in p["notes"])
    # single: the user's choice wins
    p = P.fit_gpus(_moe_facts(), rep, mode="single")
    assert p["gpu_mode"] == "single" and p["peer"] is None
    # a model that fits GPU 0: no overflow (auto), and an explicit overflow is refused with a reason
    small = _moe_facts(size_mib=9000)
    assert P.fit_gpus(small, rep)["peer"] is None
    with pytest.raises(ValueError, match="overflow"):
        P.fit_gpus(small, rep, mode="overflow")
    # a second GPU without room or on a too-slow link is left out (auto), refused when asked for
    for r in (_two_gpu_rep(free1=900), _two_gpu_rep(link1=0.4)):
        assert P.fit_gpus(_moe_facts(), r)["peer"] is None
        with pytest.raises(ValueError):
            P.fit_gpus(_moe_facts(), r, mode="overflow")
    # only GPU 0 allowed: single
    assert P.fit_gpus(_moe_facts(), rep, gpus="0")["peer"] is None
    # planned modes are named but refused for now; unknown GPUs refused
    for m in ("split", "replicas"):
        with pytest.raises(ValueError, match="not available yet"):
            P.fit_gpus(_moe_facts(), rep, mode=m)
    with pytest.raises(ValueError):
        P.fit_gpus(_moe_facts(), rep, gpus="0,3")
    # the CLI takes the options
    a = cli.build_parser().parse_args(["serve", "x.atse", "--gpus", "0,1", "--gpu-mode", "overflow"])
    assert a.gpus == "0,1" and a.gpu_mode == "overflow"


def test_mtp_choice():
    """12-17: MTP drafts on when the model has a head, one user decodes and most weights are on the GPU."""
    from atse_local import plan as P
    rep16 = _two_gpu_rep()
    f = dict(_moe_facts(23300), mtp=True)
    p = P.fit_gpus(f, rep16, gpus="0")
    assert p["placement"] == "split" and p["mtp"] == P.MTP_DRAFTS
    assert any("MTP drafts on" in n for n in p["notes"])
    # a 6 GB card: few experts on the GPU -> off, with the reason
    p = P.fit_gpus(f, rep16, gpus="1")
    assert p["device"] == 1 and p["placement"] == "split" and p["mtp"] == 0
    assert any("MTP drafts off" in n for n in p["notes"])
    # no head: off and no note; several users: off
    p = P.fit_gpus(_moe_facts(23300), rep16, gpus="0")
    assert p["mtp"] == 0 and not any("MTP" in n for n in p["notes"])
    assert P.mtp_choice(f, {"placement": "gpu", "users": 4}) == 0
    assert P.mtp_choice(f, {"placement": "gpu", "users": 1}) == P.MTP_DRAFTS
    # the CLI: no --mtp = the plan decides (None); --mtp 0 = off
    assert cli.build_parser().parse_args(["serve", "x.atse"]).mtp is None
    assert cli.build_parser().parse_args(["serve", "x.atse", "--mtp", "0"]).mtp == 0


class _Range(http.server.BaseHTTPRequestHandler):
    data = b""

    def do_GET(self):  # noqa: N802
        rng = self.headers.get("Range")
        body, code = self.data, 200
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            if start >= len(self.data):
                self.send_response(416)
                self.end_headers()
                return
            body, code = self.data[start:], 206
        if self.path.endswith("/missing"):
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture()
def server():
    _Range.data = os.urandom(3 * download.CHUNK + 123)
    from atse_local.app.server import LocalHTTPServer       # no reverse-DNS lookup at start (slow on macOS)
    srv = LocalHTTPServer(("127.0.0.1", 0), _Range)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", _Range.data
    srv.shutdown()


def test_download_resume_and_hash(tmp_path, server):
    url, data = server
    sha = hashlib.sha256(data).hexdigest()
    dst = str(tmp_path / "d" / "m.atse")
    os.makedirs(os.path.dirname(dst))
    open(dst + ".part", "wb").write(data[:download.CHUNK + 7])          # an interrupted download
    download.fetch(url + "/m.atse", dst, sha, len(data), token="", out=open(os.devnull, "w"))
    assert open(dst, "rb").read() == data and not os.path.exists(dst + ".part")
    dst2 = str(tmp_path / "bad.atse")
    with pytest.raises(SystemExit, match="sha256"):
        download.fetch(url + "/m.atse", dst2, "0" * 64, None, token="", out=open(os.devnull, "w"))
    assert not os.path.exists(dst2) and not os.path.exists(dst2 + ".part")
    with pytest.raises(SystemExit, match="not found"):
        download.fetch(url + "/missing", str(tmp_path / "x"), None, None, token="", out=open(os.devnull, "w"))
    assert download.hf_url("org/m", "a b.atse").endswith("/org/m/resolve/main/a%20b.atse")


def test_pull_from_catalog(tmp_path, server, monkeypatch, capsys):
    url, data = server
    monkeypatch.setenv("HF_ENDPOINT", url)
    cat = {"models": [{"name": "tiny", "title": "Tiny", "license": "apache-2.0", "quants": {
        "q4": {"repo": "org/tiny", "file": "tiny.atse", "sha256": hashlib.sha256(data).hexdigest(),
               "bytes": len(data)}}}]}
    cp = tmp_path / "cat.json"
    cp.write_text(json.dumps(cat))
    assert cli.main(["pull", "tiny", "--catalog", str(cp)]) == 0
    assert store.resolve("tiny:q4") and store.installed()[0]["kind"] == "catalog"
    assert cli.main(["list"]) == 0 and "tiny:q4" in capsys.readouterr().out


def _tiny_catalog(tmp_path, data) -> str:
    cp = tmp_path / "cat.json"
    cp.write_text(json.dumps({"models": [{"name": "tiny", "title": "Tiny", "license": "apache-2.0", "quants": {
        "q4": {"repo": "org/tiny", "file": "tiny.atse", "sha256": hashlib.sha256(data).hexdigest(),
               "bytes": len(data)}}}]}))
    return str(cp)


def test_models_folder_setting(tmp_path, server, monkeypatch, capsys):
    """0.1.5: the models folder is a saved setting; downloads go there; $ATSE_MODELS_DIR overrides it."""
    url, data = server
    monkeypatch.setenv("HF_ENDPOINT", url)
    assert store.models_dir() == store.default_models_dir() and store.models_dir_source() == "default"
    big = tmp_path / "big drive" / "models"                     # a space in the path, as on many PCs
    assert cli.main(["config", "models-dir", str(big)]) == 0
    assert store.models_dir() == str(big) and store.models_dir_source() == "config"
    assert json.load(open(store.config_path()))["models_dir"] == str(big)
    assert cli.main(["pull", "tiny:q4", "--catalog", _tiny_catalog(tmp_path, data)]) == 0
    assert store.resolve("tiny:q4").startswith(str(big))
    assert cli.main(["config"]) == 0 and str(big) in capsys.readouterr().out
    monkeypatch.setenv("ATSE_MODELS_DIR", str(tmp_path / "env"))
    assert store.models_dir() == str(tmp_path / "env") and store.models_dir_source() == "env"
    monkeypatch.delenv("ATSE_MODELS_DIR")
    assert cli.main(["config", "models-dir", "default"]) == 0
    assert store.models_dir() == store.default_models_dir() and "models_dir" not in store.load_config()
    with pytest.raises(SystemExit):                             # argparse: not one of the settings
        cli.main(["config", "colour", "blue"])


def test_free_space_checked_before_download(tmp_path, server, monkeypatch):
    url, data = server
    monkeypatch.setenv("HF_ENDPOINT", url)
    monkeypatch.setattr(store, "free_bytes", lambda path: 10 << 20)          # 10 MB free: under the 1 GB margin
    with pytest.raises(SystemExit, match="not enough disk space"):
        cli.main(["pull", "tiny:q4", "--catalog", _tiny_catalog(tmp_path, data)])
    assert not store.installed()
    assert not any(f.endswith(".part") for _, _, fs in os.walk(store.home()) for f in fs)


@pytest.mark.parametrize("copy", [False, True])
def test_move_models(tmp_path, server, monkeypatch, copy):
    """Same drive: renamed; another drive (forced here): copied, size + sha256 checked, then the original deleted.
    The folder setting follows; moving into the same folder or a folder inside it is refused."""
    url, data = server
    monkeypatch.setenv("HF_ENDPOINT", url)
    assert cli.main(["pull", "tiny:q4", "--catalog", _tiny_catalog(tmp_path, data)]) == 0
    old = os.path.dirname(store.resolve("tiny:q4"))
    with pytest.raises(SystemExit, match="already in"):
        store.move_models(store.models_dir())
    with pytest.raises(SystemExit, match="inside"):
        store.move_models(os.path.join(store.models_dir(), "sub"))
    new = tmp_path / "other"
    moved = store.move_models(str(new), log=lambda *a: None, force_copy=copy)
    assert moved == ["tiny:q4"] and store.models_dir() == str(new)
    p = store.resolve("tiny:q4")
    assert p.startswith(str(new)) and open(p, "rb").read() == data and not os.path.exists(old)
    if copy:                                                    # a bad copy is refused, the original kept
        monkeypatch.setattr(store, "_sha256", lambda path: "0" * 64)
        with pytest.raises(SystemExit, match="sha256"):
            store.move_models(str(tmp_path / "third"), log=lambda *a: None, force_copy=True)
        assert store.resolve("tiny:q4") == p and store.models_dir() == str(new)


def _rep(vram_free, ram_free=24000, gpus=1, cuda=True):
    g = [{"index": i, "name": f"GPU{i}", "vram_mib": 16384, "free_mib": vram_free if i == 0 else 5000}
         for i in range(gpus)]
    return {"gpus": g, "ram": {"total_mib": 32768, "free_mib": ram_free}, "cpu": {"expert_threads": 11},
            "backends": {"cuda": cuda, "portable": False, "cpu": True}}


MOE = {"size_mib": 15180, "embed_mib": 970, "layers": 40, "kv_layers": 10, "kv_heads": 2, "head_dim": 256,
       "native_context": 262144, "moe": True, "experts": 256}
DENSE = {"size_mib": 5000, "embed_mib": 600, "layers": 36, "kv_layers": 36, "kv_heads": 8, "head_dim": 128,
         "native_context": 40960, "moe": False, "experts": 0}


def test_plan_fits_gpu_split_or_none():
    from atse_local import plan as P
    p = P.fit(MOE, _rep(16000))                     # all on the GPU (embedding moved to RAM if needed)
    assert p["placement"] == "gpu" and p["context"] == 32768 and p["fits"]
    p = P.fit(MOE, _rep(12000))                     # MoE: split VRAM / RAM
    assert p["placement"] == "split" and p["ram_mib"] > 0 and p["cpu_threads"] == 11
    p = P.fit(MOE, _rep(12000, ram_free=4000))      # not enough RAM either
    assert p["placement"] == "none" and not p["fits"]
    p = P.fit(DENSE, _rep(4000))                    # dense models never split
    assert p["placement"] == "none"
    p = P.fit(DENSE, _rep(12000))
    assert p["placement"] == "gpu" and p["context"] == 32768
    assert any("not used" in n for n in P.fit(DENSE, _rep(12000, gpus=2))["notes"])


def test_plan_serve_users_and_overrides():
    from atse_local import plan as P
    p = P.fit(DENSE, _rep(15000), purpose="serve")
    assert p["context"] == 8192 and 1 < p["users"] <= 8
    p = P.fit(DENSE, _rep(15000), purpose="serve", users=2, context=4096)
    assert p["users"] == 2 and p["context"] == 4096
    assert P.fit(MOE, _rep(12000), purpose="serve")["users"] == 1    # split MoE: one user


def test_plan_recommend_orders_best_first():
    from atse_local import catalog as K
    from atse_local import plan as P
    recs = P.recommend(K.load(), _rep(15500))
    order = {"gpu": 0, "split": 1, "none": 2, "unknown": 3}   # 0.1.3: unknown size last
    assert [order[r["where"]] for r in recs] == sorted(order[r["where"]] for r in recs)
    big = next(r for r in recs if r["model"] == "qwen3.6-35b-a3b")
    assert big["quant"] == "summa" and big["where"] == "split"     # 16 GB GPU: split across VRAM + RAM


def test_atse_no_args_opens_shell(monkeypatch):
    import atse.cli
    import atse_local.cli
    seen = {}
    monkeypatch.setattr(atse_local.cli, "cmd_shell", lambda a: seen.setdefault("shell", True) and 0)
    assert atse.cli.main([]) == 0 and seen.get("shell")


def test_version_tuple_and_min_atse():
    from atse_local import catalog as K
    assert K.version_tuple("0.1.4") == (0, 1, 4) and K.version_tuple("0.2.0rc1") == (0, 2, 0)
    assert K.version_tuple("0.1.10") > K.version_tuple("0.1.9")
    m, _, e = K.find(K.load(), "qwen3.6-35b-a3b", "quality")
    assert e.get("min_atse") and K.version_tuple(e["min_atse"]) >= (0, 1, 4)    # 5-bit experts need 0.1.4


def test_earlier_file_name_still_found_and_not_downloaded_again(tmp_path, monkeypatch):
    import io
    from atse_local import catalog as K
    from atse_local import pull, store
    assert K.find(K.load(), "qwen3.6-35b-a3b", "quality")[1] == "summa"
    monkeypatch.setenv("ATSE_MODELS_DIR", str(tmp_path))
    (tmp_path / "m" / "quality").mkdir(parents=True)
    (tmp_path / "m" / "quality" / "model.atse").write_bytes(b"1234")
    pull.reuse("m", "summa", {"was": ["quality"], "bytes": 5}, io.StringIO())      # another file: left alone
    assert not (tmp_path / "m" / "summa").exists()
    pull.reuse("m", "summa", {"was": ["quality"], "bytes": 4}, io.StringIO())
    assert (tmp_path / "m" / "summa" / "model.atse").read_bytes() == b"1234" and not (tmp_path / "m" / "quality").exists()


def test_ram_parsers_any_os():
    # macOS vm_stat: free + inactive + speculative pages at the stated page size
    text = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free:                               65536.\n"
            "Pages active:                            400000.\n"
            "Pages inactive:                          131072.\n"
            "Pages speculative:                        65536.\n")
    assert hw.parse_vm_stat(text) == (65536 + 131072 + 65536) * 16384 >> 20
    assert hw.parse_vm_stat("") is None
    assert hw.parse_vm_stat("Mach Virtual Memory Statistics: (page size of 4096 bytes)\nPages active: 5.\n") is None
    # nvidia-smi without the PCIe fields (older drivers): the GPU is still listed, link unknown
    g = hw.parse_nvidia_smi("0, NVIDIA GeForce RTX 3060, 12288, 11000, 8.6\n")[0]
    assert g["vram_mib"] == 12288 and g["link_gbs"] is None
    # any OS: ram_mib answers without raising
    r = hw.ram_mib()
    assert set(r) == {"total_mib", "free_mib"}


def test_saved_gpu_choice(monkeypatch, tmp_path):
    # /set gpus and /set gpu-mode in the `atse` app hold for `atse serve` and the web app (no flag given)
    from atse_local import shell as S
    monkeypatch.setenv("ATSE_HOME", str(tmp_path / "home"))
    assert S.saved_gpu_choice() == (None, None)
    os.makedirs(tmp_path / "home")
    with open(tmp_path / "home" / S.STATE_FILE, "w", encoding="utf-8") as f:
        json.dump({"settings": {"gpus": "0,1", "gpu_mode": "overflow"}}, f)
    assert S.saved_gpu_choice() == ("0,1", "overflow")
    with open(tmp_path / "home" / S.STATE_FILE, "w", encoding="utf-8") as f:
        f.write("not json")
    assert S.saved_gpu_choice() == (None, None)


def test_atse_forwards_every_app_command():
    """`atse desktop` and `atse link` were missing from the list (found by the release check of 12-21)."""
    import argparse

    from atse import cli
    from atse_local.cli import build_parser
    sub = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    assert set(sub.choices) == set(cli.LOCAL_COMMANDS)


def test_installed_tokenizers_has_what_the_server_calls():
    """tokenizers 1.0 dropped encode and token_to_id: fresh installs of 0.1.7 could not load a model (12-21)."""
    tk = pytest.importorskip("tokenizers")
    t = tk.Tokenizer(tk.models.WordLevel({"a": 0, "<e>": 1}, unk_token="<e>"))
    t.pre_tokenizer = tk.pre_tokenizers.Whitespace()
    t = tk.Tokenizer.from_str(t.to_str())
    assert t.encode("a a", add_special_tokens=False).ids == [0, 0]
    assert t.token_to_id("<e>") == 1 and t.token_to_id("nope") is None and t.decode([0]) == "a"


# ---- 12-24: the any-GPU engine (AMD, Intel, Apple, older NVIDIA)
def _adapters():
    return [{"index": 0, "name": "AMD Radeon RX 7800 XT", "backend": "Vulkan", "kind": "DiscreteGpu", "driver": ""},
            {"index": 1, "name": "AMD Radeon(TM) Graphics", "backend": "Vulkan", "kind": "IntegratedGpu", "driver": ""},
            {"index": 2, "name": "AMD Radeon RX 7800 XT", "backend": "Dx12", "kind": "DiscreteGpu", "driver": ""},
            {"index": 3, "name": "Microsoft Basic Render Driver", "backend": "Dx12", "kind": "Cpu", "driver": ""}]


def _portable_rep(adapters=None, vram=None):
    ram = {"total_mib": 32768, "free_mib": 20000}
    g = hw.portable_gpus(ram, _adapters() if adapters is None else adapters,
                         {"AMD Radeon RX 7800 XT": 16384} if vram is None else vram)
    return {"gpus": g, "ram": ram, "cpu": {}, "backends": {"cuda": False, "portable": True, "cpu": True}}


def test_portable_gpus():
    g = _portable_rep()["gpus"]
    assert [x["index"] for x in g] == [0, 1]                  # not the second API of the same card, nor software drawing
    assert (g[0]["vendor"], g[0]["vram_mib"], g[0]["free_mib"], g[0]["shared"]) == ("amd", 16384, 15360, False)
    assert g[1]["shared"] and g[1]["free_mib"] == 10000
    two = [_adapters()[0], {**_adapters()[0], "index": 1}]
    assert len(_portable_rep(two)["gpus"]) == 2               # two equal cards are two cards
    assert not hw.cuda_ok({"compute_cap": "6.1"}) and hw.cuda_ok({"compute_cap": "7.5"}) and hw.cuda_ok({"compute_cap": "[N/A]"})


def test_portable_plan():
    from atse_local import plan as P
    rep = _portable_rep()
    p = P.fit(DENSE, rep)
    assert (p["backend"], p["device"], p["placement"], p["context"], p["kv"]) == ("portable", 0, "gpu", 8192, "16-bit")
    assert P.engine_of(p) == "portable" and p["users"] == 1 and p["fits"] and not p["mtp"]
    assert P.fit_gpus(DENSE, rep, purpose="serve")["users"] == 1
    assert cli.best_device(rep)[:2] == ("portable", 0)
    no = P.fit(MOE, rep)
    assert not no["fits"] and "NVIDIA" in no["notes"][0]
    assert not P.fit(DENSE, rep, device=1, context=40960)["fits"]             # 10 GB of shared RAM
    unknown = P.fit(DENSE, _portable_rep(vram={}))                            # size not reported: try, and say so
    assert unknown["fits"] and any("not known" in n for n in unknown["notes"])
    none = P.fit(DENSE, _portable_rep([]))
    assert not none["fits"] and "driver" in none["notes"][0]
    cat = {"models": [{"name": "m", "title": "m", "tags": ["moe"], "quants": {"b4": {"bytes": 1 << 30}}},
                      {"name": "d", "title": "d", "tags": [], "quants": {"b4": {"bytes": 1 << 30}}}]}
    assert {r["model"]: r["where"] for r in P.recommend(cat, rep)} == {"d": "gpu", "m": "none"}


def test_report_picks_the_engine(monkeypatch):
    nv = [{"index": 0, "name": "GeForce GTX 1080", "vram_mib": 8192, "free_mib": 8000, "compute_cap": "6.1"}]
    monkeypatch.delenv("ATSE_BACKEND", raising=False)
    monkeypatch.setattr(hw, "nvidia_gpus", lambda: nv)
    monkeypatch.setattr(hw, "backends", lambda: {"cuda": True, "portable": True, "cpu": True})
    monkeypatch.setattr(hw, "portable_gpus", lambda ram: [{"index": 0, "name": "GeForce GTX 1080", "engine": "portable"}])
    r = hw.report()
    assert r["gpus"][0].get("engine") == "portable" and not r["backends"]["cuda"]      # too old for the CUDA engine
    nv[0]["compute_cap"] = "8.6"
    assert "engine" not in hw.report()["gpus"][0]
    monkeypatch.setenv("ATSE_BACKEND", "portable")
    assert hw.report()["gpus"][0]["engine"] == "portable"
