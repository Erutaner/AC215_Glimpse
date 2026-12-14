"""The GKE promotion step, against a stand-in Kubernetes API.

The fake cluster behaves like the real one where it matters: the search service loads the
bundle named in the ConfigMap when its pod template changes, the Deployment reports a
finished rollout only when the new pod is ready, and putting the old template back returns
to the old pod.
"""

import base64
import json
import sys
import types
from urllib.parse import urlparse

import pytest

import pipeline

BUNDLES = "https://storage.googleapis.com/glimpse-512102-data/indexes"
PROD = f"{BUNDLES}/ms4-siglip-b16-r64-312k"
SMALL = f"{BUNDLES}/ms3-siglip-b16-r64-30k"
STAMP = "kubectl.kubernetes.io/restartedAt"


class FakeCluster:
    """mode: ok (new bundle loads), stuck (new pod never ready), wrong (pod loads another bundle)."""

    def __init__(self, current=PROD, previous="", nodes=1, mode="ok"):
        self.cm = {"INDEX_URI": current, "PREVIOUS_INDEX_URI": previous}
        self.nodes, self.mode = nodes, mode
        self.annotations = {STAMP: "2026-12-11T22:00:00Z"}
        self.original_stamp = self.annotations[STAMP]
        self.generation = 1
        self.loaded = current.rsplit("/", 1)[-1]
        self.writes = []
        self.resizes = []

    # what the Deployment reports
    def deployment(self):
        back_to_old = self.annotations.get(STAMP) == self.original_stamp
        ready = self.mode != "stuck" or back_to_old
        st = {"observedGeneration": self.generation, "updatedReplicas": 1 if ready else 0,
              "availableReplicas": 1, **({} if ready else {"unavailableReplicas": 1})}
        return {"metadata": {"generation": self.generation}, "spec": {"replicas": 1, "template": {
            "metadata": {"annotations": dict(self.annotations)}}}, "status": st}

    def handle(self, method, path, body):
        if path == "/api/v1/nodes":
            ready = {"status": {"conditions": [{"type": "Ready", "status": "True"}]}}
            return {"items": [ready] * self.nodes}
        if path.endswith("/configmaps/search-index"):
            if method == "PATCH":
                self.writes.append(("configmap", body["data"]))
                self.cm.update(body["data"])
            return {"data": dict(self.cm)}
        if path.endswith("/deployments/search-service"):
            if method == "PATCH":
                stamp = body["spec"]["template"]["metadata"]["annotations"][STAMP]
                self.writes.append(("restart", stamp))
                if stamp is None:
                    self.annotations.pop(STAMP, None)
                else:
                    self.annotations[STAMP] = stamp
                self.generation += 1
                if self.annotations.get(STAMP) == self.original_stamp:
                    pass  # the old pod, which still has the bundle it loaded
                elif self.mode == "ok":
                    self.loaded = self.cm["INDEX_URI"].rsplit("/", 1)[-1]
                elif self.mode == "wrong":
                    self.loaded = "some-other-bundle"
            return self.deployment()
        if "/pods" in path:
            return {"items": [{"metadata": {"name": "search-service-abc"}}]}
        if path.endswith("/services/search-service:http/proxy/v1/info"):
            return {"model": {"name": "siglip-vit-b16"},
                    "index": {"name": self.loaded, "photos": 30119 if "30k" in self.loaded else 312479}}
        raise AssertionError(f"unexpected call {method} {path}")


class Response:
    def __init__(self, body, status=200):
        self.status_code, self._body = status, body
        self.text = json.dumps(body)

    def json(self):
        return self._body


@pytest.fixture
def cluster(monkeypatch):
    holder = {}

    class AuthorizedSession:
        def __init__(self, creds):
            self.verify = True

        def get(self, url, **kw):
            assert url.startswith("https://container.googleapis.com/v1/projects/glimpse-512102/locations/")
            return Response({"endpoint": "10.0.0.1",
                             "masterAuth": {"clusterCaCertificate": base64.b64encode(b"ca").decode()}})

        def post(self, url, json=None, timeout=None):
            assert url.endswith("/clusters/glimpse/nodePools/default-pool:setSize")
            c = holder["c"]
            c.resizes.append(json["nodeCount"])
            c.nodes = json["nodeCount"]
            return Response({"name": "operation-1"})

        def request(self, method, url, data=None, headers=None, timeout=None):
            u = urlparse(url)
            assert u.netloc == "10.0.0.1" and self.verify is not True  # the cluster's CA, not the system one
            path = u.path + (f"?{u.query}" if u.query else "")
            return Response(holder["c"].handle(method, path, json.loads(data) if data else None))

    auth = types.ModuleType("google.auth")
    auth.default = lambda scopes=None: (object(), "glimpse-512102")
    transport = types.ModuleType("google.auth.transport")
    requests_mod = types.ModuleType("google.auth.transport.requests")
    requests_mod.AuthorizedSession = AuthorizedSession
    auth.transport = transport
    transport.requests = requests_mod
    monkeypatch.setitem(sys.modules, "google.auth", auth)
    monkeypatch.setitem(sys.modules, "google.auth.transport", transport)
    monkeypatch.setitem(sys.modules, "google.auth.transport.requests", requests_mod)
    import google

    monkeypatch.setattr(google, "auth", auth, raising=False)

    def make(**kw):
        holder["c"] = FakeCluster(**kw)
        return holder["c"]

    return make


def run(action="promote", uri="", timeout_s=5, start=False):
    out = pipeline.promote_to_gke.python_func(index_uri=uri, project="glimpse-512102", zone="us-central1-a",
                                              cluster="glimpse", namespace="glimpse", action=action,
                                              timeout_s=timeout_s, poll_s=0, start_if_stopped=start)
    return json.loads(out)


def test_promotes_a_gs_bundle_and_records_the_previous_one(cluster):
    c = cluster()
    out = run(uri="gs://glimpse-512102-data/indexes/ms3-siglip-b16-r64-30k")
    assert c.cm == {"INDEX_URI": SMALL, "PREVIOUS_INDEX_URI": PROD}  # gs:// became the public HTTPS form
    assert out["index"] == "ms3-siglip-b16-r64-30k" and out["photos"] == 30119 and out["changed"] is True
    assert [w[0] for w in c.writes] == ["configmap", "restart"]


def test_rollback_serves_the_previous_bundle(cluster):
    c = cluster(current=SMALL, previous=PROD)
    out = run("rollback")
    assert c.cm == {"INDEX_URI": PROD, "PREVIOUS_INDEX_URI": SMALL}
    assert out["index"] == "ms4-siglip-b16-r64-312k"


def test_bundle_that_never_comes_up_is_rolled_back(cluster):
    c = cluster(mode="stuck")
    with pytest.raises(RuntimeError, match="did not come up"):
        run(uri=SMALL, timeout_s=0)
    assert c.cm == {"INDEX_URI": PROD, "PREVIOUS_INDEX_URI": ""}
    assert c.annotations[STAMP] == c.original_stamp  # back on the old pod template
    assert c.loaded == "ms4-siglip-b16-r64-312k"


def test_pod_serving_another_bundle_is_rolled_back(cluster):
    c = cluster(mode="wrong")
    with pytest.raises(RuntimeError, match="expected 'ms3-siglip-b16-r64-30k'"):
        run(uri=SMALL)
    assert c.cm["INDEX_URI"] == PROD
    assert c.annotations[STAMP] == c.original_stamp


def test_stopped_cluster_is_refused_and_nothing_changes(cluster):
    c = cluster(nodes=0)
    with pytest.raises(RuntimeError, match="no ready nodes"):
        run(uri=SMALL)
    assert c.writes == []


def test_stopped_cluster_is_started_for_the_promotion_and_stopped_again(cluster):
    c = cluster(nodes=0)
    out = run(uri=SMALL, start=True)
    assert out["index"] == "ms3-siglip-b16-r64-30k"
    assert c.resizes == [1, 0] and c.nodes == 0


def test_cluster_started_for_a_failed_promotion_is_stopped_again(cluster):
    c = cluster(nodes=0, mode="wrong")
    with pytest.raises(RuntimeError, match="is served again"):
        run(uri=SMALL, start=True)
    assert c.resizes == [1, 0] and c.cm["INDEX_URI"] == PROD


def test_running_cluster_is_left_running(cluster):
    c = cluster(nodes=1)
    run(uri=SMALL, start=True)
    assert c.resizes == []


def test_bad_uri_is_refused_before_the_cluster_is_started(cluster):
    c = cluster(nodes=0)
    with pytest.raises(ValueError):
        run(uri="/local/path", start=True)
    assert c.resizes == []


def test_status_changes_nothing(cluster, capsys):
    c = cluster(previous=SMALL)
    out = run("status")
    assert out["configured"] == PROD and out["serving"]["index"] == "ms4-siglip-b16-r64-312k"
    assert c.writes == []


def test_same_bundle_again_is_not_restarted(cluster):
    c = cluster()
    out = run(uri=PROD)
    assert out["changed"] is False and c.writes == []


def test_rollback_without_a_previous_bundle_is_refused(cluster):
    c = cluster(previous="")
    with pytest.raises(RuntimeError, match="no previous index"):
        run("rollback")
    assert c.writes == []


@pytest.mark.parametrize("bad", ["", "/local/path", "s3://bucket/x"])
def test_promote_needs_a_gs_or_https_uri(cluster, bad):
    c = cluster()
    with pytest.raises(ValueError):
        run(uri=bad)
    assert c.writes == []


def test_unknown_action_is_refused():
    with pytest.raises(ValueError, match="unknown action"):
        run("delete")


# ---------------------------------------------------------------- command line


@pytest.mark.parametrize("target, expected", [
    ("ms5-candidate", "gs://glimpse-512102-data/indexes/ms5-candidate"),
    ("gs://b/indexes/x", "gs://b/indexes/x"),
    (PROD, PROD),
    ("", ""),
])
def test_bundle_uri(target, expected):
    assert pipeline.bundle_uri(target) == expected


def test_promote_command_passes_the_run_bundle(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline.promote_to_gke, "python_func", lambda **kw: calls.append(kw) or "{}")
    assert pipeline.main(["promote", "ms5-candidate"]) == 0
    assert calls[0]["index_uri"] == "gs://glimpse-512102-data/indexes/ms5-candidate"
    assert calls[0]["action"] == "promote" and calls[0]["cluster"] == pipeline.CLUSTER
    assert pipeline.main(["promote", "--rollback"]) == 0 and calls[1]["action"] == "rollback"
    assert pipeline.main(["promote", "--status"]) == 0 and calls[2]["action"] == "status"


@pytest.mark.parametrize("args", [["promote"], ["promote", "x", "--rollback"], ["promote", "--status", "--rollback"]])
def test_promote_command_needs_exactly_one_mode(args, capsys):
    with pytest.raises(SystemExit) as error:
        pipeline.main(args)
    assert error.value.code == 2
