import re

import pytest

import dpnp


@pytest.fixture(autouse=True)
def reset_deprecated_values(monkeypatch):
    # drop values assigned by other tests
    monkeypatch.setattr(dpnp.config, "_deprecated_values", {})


_SETTINGS = [
    "__DPNP_QUEUE_GPU__",
    "__DPNP_OUTPUT_NUMPY__",
    "__DPNP_OUTPUT_DPCTL_DEFAULT_SHARED__",
    "__DPNP_ORIGIN__",
    "__DPNP_RAISE_EXCEPION_ON_NUMPY_FALLBACK__",
]


class TestDeprecatedSettings:
    @pytest.mark.parametrize(
        "name, env, default",
        [
            ("__DPNP_QUEUE_GPU__", "DPNP_QUEUE_GPU", 0),
            ("__DPNP_OUTPUT_NUMPY__", "DPNP_OUTPUT_NUMPY", 0),
            (
                "__DPNP_OUTPUT_DPCTL_DEFAULT_SHARED__",
                "DPNP_OUTPUT_DPCTL_DEFAULT_SHARED",
                0,
            ),
            ("__DPNP_ORIGIN__", "DPNP_ORIGIN", 0),
            (
                "__DPNP_RAISE_EXCEPION_ON_NUMPY_FALLBACK__",
                "DPNP_RAISE_EXCEPION_ON_NUMPY_FALLBACK",
                1,
            ),
        ],
    )
    def test_read_warns(self, monkeypatch, name, env, default):
        monkeypatch.delenv(env, raising=False)
        with pytest.warns(DeprecationWarning, match=re.escape(name)):
            value = getattr(dpnp.config, name)
        assert value == default

    @pytest.mark.parametrize("name", _SETTINGS)
    def test_write_warns(self, name):
        with pytest.warns(DeprecationWarning, match=re.escape(name)):
            setattr(dpnp.config, name, 1)

        # a later read must still warn
        with pytest.warns(DeprecationWarning, match=re.escape(name)):
            value = getattr(dpnp.config, name)
        assert value == 1

    @pytest.mark.parametrize("name", _SETTINGS)
    def test_monkeypatch_warns(self, name):
        # code that still patches the setting warns rather than fails
        with pytest.warns(DeprecationWarning, match=re.escape(name)):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(dpnp.config, name, 0)

    @pytest.mark.parametrize(
        "name, env, default",
        [
            ("__DPNP_QUEUE_GPU__", "DPNP_QUEUE_GPU", 0),
            (
                "__DPNP_RAISE_EXCEPION_ON_NUMPY_FALLBACK__",
                "DPNP_RAISE_EXCEPION_ON_NUMPY_FALLBACK",
                1,
            ),
        ],
    )
    def test_delete_restores_default(self, monkeypatch, name, env, default):
        monkeypatch.delenv(env, raising=False)
        with pytest.warns(DeprecationWarning, match=re.escape(name)):
            setattr(dpnp.config, name, 1 - default)
        with pytest.warns(DeprecationWarning, match=re.escape(name)):
            delattr(dpnp.config, name)
        with pytest.warns(DeprecationWarning, match=re.escape(name)):
            assert getattr(dpnp.config, name) == default

    def test_delete_other_name(self):
        with pytest.raises(AttributeError):
            delattr(dpnp.config, "__DPNP_UNKNOWN__")

    def test_unknown_name(self):
        with pytest.raises(AttributeError, match="has no attribute"):
            getattr(dpnp.config, "__DPNP_UNKNOWN__")
