import subprocess
import sys
import threading
import warnings

import dpctl
import numpy
import pytest
from numpy.testing import (
    assert_allclose,
    assert_array_equal,
    assert_equal,
    assert_raises,
)

import dpnp
import dpnp.tensor as dpt
from dpnp.exceptions import ExecutionPlacementError
from dpnp.random import RandomState

from .helper import (
    get_all_dtypes,
    get_float_dtypes,
    has_support_aspect64,
    numpy_version,
)
from .test_random_generator import (
    _assert_same_error,
    _held_by_another_thread,
)

float_dtypes = get_float_dtypes(no_float16=True)
list_of_usm_types = ["host", "device", "shared"]

# method name, positional parameters, whether the samples are floats
distributions = [
    ("beta", (0.5, 2.0), True),
    ("binomial", (10, 0.3), False),
    ("chisquare", (3.0,), True),
    ("exponential", (2.0,), True),
    ("f", (5.0, 7.0), True),
    ("gamma", (3.0, 2.0), True),
    ("geometric", (0.3,), False),
    ("gumbel", (1.0, 2.0), True),
    ("hypergeometric", (10, 5, 7), False),
    ("laplace", (1.0, 2.0), True),
    ("logistic", (1.0, 2.0), True),
    ("lognormal", (0.0, 0.5), True),
    ("logseries", (0.6,), False),
    ("negative_binomial", (3.0, 0.4), False),
    ("noncentral_chisquare", (3.0, 2.0), True),
    ("noncentral_f", (5.0, 7.0, 2.0), True),
    ("normal", (1.0, 2.0), True),
    ("pareto", (5.0,), True),
    ("poisson", (4.0,), False),
    ("power", (3.0,), True),
    ("rayleigh", (2.0,), True),
    ("standard_cauchy", (), True),
    ("standard_exponential", (), True),
    ("standard_gamma", (0.5,), True),
    ("standard_normal", (), True),
    ("standard_t", (5.0,), True),
    ("triangular", (0.0, 1.0, 3.0), True),
    ("uniform", (-1.0, 2.0), True),
    ("vonmises", (0.5, 2.0), True),
    ("wald", (1.0, 2.0), True),
    ("weibull", (2.0,), True),
    ("zipf", (3.0,), False),
    ("random_sample", (), True),
    ("randint", (-3, 7), False),
    ("tomaxint", (), False),
]
float_distributions = [d[:2] for d in distributions if d[2]]


def _all_devices():
    return [
        dev for dev in dpctl.get_devices() if not dev.has_aspect_accelerator
    ]


def _device_id(device):
    # str() holds the address, which differs between pytest-xdist workers
    return device.filter_string


class TestAPI:
    def test_methods(self):
        public = lambda c: {n for n in dir(c) if not n.startswith("_")}
        missing = public(numpy.random.RandomState) - public(RandomState)
        assert not missing

    def test_import_without_docstrings(self):
        # python -OO strips the docstrings that the functions fill in
        subprocess.run(
            [sys.executable, "-OO", "-c", "import dpnp.random"], check=True
        )

    def test_module_functions(self):
        # NumPy's other bit generators are not provided
        bit_generators = {"MT19937", "PCG64", "Philox", "SFC64"}
        missing = set(numpy.random.__all__) - set(dpnp.random.__all__)
        assert missing == bit_generators


class TestSeed:
    @pytest.mark.parametrize(
        "seed",
        [
            0,
            4294967295,
            numpy.uint32(5),
            [0],
            [4294967295],
            [2, 7, 15],
            [4, 3, 2, 1],
            (85, 6, 17),
            range(3),
            numpy.arange(3, dtype=numpy.int32),
            dpnp.arange(3, dtype=dpnp.int32),
        ],
    )
    def test_reproducible(self, seed):
        a1 = RandomState(seed).random_sample(15)
        a2 = RandomState(seed).random_sample(15)
        assert_array_equal(a1, a2)

    def test_distinct(self):
        a1 = RandomState(1).random_sample(8)
        a2 = RandomState(2).random_sample(8)
        assert not (a1 == a2).any()

    def test_none(self):
        a1 = RandomState().random_sample(8)
        a2 = RandomState(None).random_sample(8)
        assert not (a1 == a2).any()

    @pytest.mark.parametrize(
        "seed",
        [
            -1,
            4294967296,
            [-3, 7],
            (1, 7, 4294967296),
            [],
            (),
            [[1, 2, 3]],
            [[1, 2, 3], [4, 5, 6]],
            numpy.array([], dtype=numpy.int64),
            0.5,
            -1.5,
            [-0.3],
            (1.7, 3),
            "text",
            numpy.arange(0, 1, 0.5),
        ],
    )
    def test_invalid(self, seed):
        _assert_same_error(
            lambda: numpy.random.RandomState(seed),
            lambda: RandomState(seed),
        )

    @pytest.mark.parametrize(
        "seed",
        [
            dpnp.arange(3, dtype=dpnp.float32),
            dpnp.array([], dtype=dpnp.int64),
            dpnp.arange(-3, 3),
        ],
    )
    def test_invalid_dpnp_array(self, seed):
        np_seed = dpnp.asnumpy(seed)
        _assert_same_error(
            lambda: numpy.random.RandomState(np_seed),
            lambda: RandomState(seed),
        )

    def test_reseed(self):
        rs = RandomState(3)
        rs.random_sample(5)
        rs.seed(7)
        assert_array_equal(rs.random_sample(5), RandomState(7).random_sample(5))

    def test_module_seed_new_queue(self):
        # the state of a queue first used after seed() is seeded from it
        dpnp.random.seed(0)
        a = dpnp.random.rand(3, sycl_queue=dpctl.SyclQueue())
        dpnp.random.seed(0)
        b = dpnp.random.rand(3, sycl_queue=dpctl.SyclQueue())
        assert_array_equal(dpnp.asnumpy(a), dpnp.asnumpy(b))

        dpnp.random.seed(1)
        c = dpnp.random.rand(3, sycl_queue=dpctl.SyclQueue())
        assert not (dpnp.asnumpy(a) == dpnp.asnumpy(c)).all()

    def test_module_seed(self):
        dpnp.random.seed(7)
        a1 = dpnp.random.random_sample(5)
        a2 = dpnp.random.random_sample(5)
        dpnp.random.seed(7)
        assert_array_equal(dpnp.random.random_sample(5), a1)
        assert_array_equal(dpnp.random.random_sample(5), a2)
        assert_array_equal(a1, RandomState(7).random_sample(5))


class TestState:
    def test_roundtrip(self):
        rs = RandomState(12)
        rs.normal(size=3)
        state = rs.get_state()
        a1 = rs.normal(size=7)
        rs.random_sample(3)
        rs.set_state(state)
        assert_array_equal(rs.normal(size=7), a1)

    def test_legacy_false(self):
        rs = RandomState(12)
        assert rs.get_state(legacy=False) == rs.get_state()

    def test_restore_on_new_instance(self):
        rs = RandomState(12)
        rs.poisson(3.0, size=10)
        state = rs.get_state()
        a1 = rs.poisson(3.0, size=10)
        rs2 = RandomState()
        rs2.set_state(state)
        assert_array_equal(rs2.poisson(3.0, size=10), a1)

    def test_module_state(self):
        dpnp.random.seed(5)
        state = dpnp.random.get_state()
        a1 = dpnp.random.random_sample(5)
        dpnp.random.set_state(state)
        assert_array_equal(dpnp.random.random_sample(5), a1)

    def test_numpy_state(self):
        state = numpy.random.RandomState(3).get_state()
        assert_raises(ValueError, RandomState().set_state, state)

    def test_not_a_state(self):
        assert_raises(ValueError, RandomState().set_state, 1)


@pytest.fixture
def restore_bit_generator():
    saved = dpnp.random.get_bit_generator()
    yield
    dpnp.random.set_bit_generator(saved)


@pytest.mark.usefixtures("restore_bit_generator")
class TestBitGenerator:
    def test_get_same_object(self):
        bg = dpnp.random.get_bit_generator()
        assert isinstance(bg, dpnp.random.Philox4x3210)
        assert dpnp.random.get_bit_generator() is bg

    def test_module_seed_keeps_object(self):
        bg = dpnp.random.get_bit_generator()
        dpnp.random.seed(3)
        assert dpnp.random.get_bit_generator() is bg
        assert_array_equal(
            dpnp.random.random_sample(5), RandomState(3).random_sample(5)
        )

    def test_set(self):
        bg = dpnp.random.PCG64DXSM(5)
        dpnp.random.set_bit_generator(bg)
        assert dpnp.random.get_bit_generator() is bg
        ref = dpnp.random.Generator(dpnp.random.PCG64DXSM(5)).random(6)
        assert_array_equal(dpnp.random.random_sample(6), ref)

    def test_shared_stream(self):
        bg = dpnp.random.PCG64DXSM(5)
        dpnp.random.set_bit_generator(bg)
        a = dpnp.random.random_sample(3)
        b = dpnp.random.Generator(bg).random(3)
        ref = dpnp.random.Generator(dpnp.random.PCG64DXSM(5)).random(6)
        assert_array_equal(dpnp.concatenate((a, b)), ref)

    def test_module_seed_reseeds_in_place(self):
        bg = dpnp.random.PCG64DXSM(5)
        dpnp.random.set_bit_generator(bg)
        dpnp.random.random_sample(3)
        dpnp.random.seed(9)
        assert dpnp.random.get_bit_generator() is bg
        assert bg.state == dpnp.random.PCG64DXSM(9).state
        ref = dpnp.random.Generator(dpnp.random.PCG64DXSM(9)).random(4)
        assert_array_equal(dpnp.random.random_sample(4), ref)

    def test_module_seed_seed_sequence(self):
        bg = dpnp.random.PCG64DXSM(1)
        dpnp.random.set_bit_generator(bg)
        seq = numpy.random.SeedSequence(5)
        dpnp.random.seed(seq)
        assert bg.state == dpnp.random.PCG64DXSM(seq).state

        a = dpnp.random.rand(3, sycl_queue=dpctl.SyclQueue())
        dpnp.random.seed(numpy.random.SeedSequence(5))
        b = dpnp.random.rand(3, sycl_queue=dpctl.SyclQueue())
        assert_array_equal(dpnp.asnumpy(a), dpnp.asnumpy(b))

    def test_module_seed_not_spawnable(self):
        class _Seq(numpy.random.bit_generator.ISeedSequence):
            def generate_state(self, n_words, dtype=numpy.uint32):
                return numpy.arange(1, n_words + 1, dtype=dtype)

        dpnp.random.set_bit_generator(dpnp.random.PCG64DXSM(1))
        dpnp.random.seed(_Seq())
        a = dpnp.random.rand(3, sycl_queue=dpctl.SyclQueue())
        dpnp.random.seed(_Seq())
        b = dpnp.random.rand(3, sycl_queue=dpctl.SyclQueue())
        assert_array_equal(dpnp.asnumpy(a), dpnp.asnumpy(b))

    def test_module_seed_children_differ(self):
        # a new queue's state and a child of the reseeded bit generator
        # are spawned from the same seed sequence, so they differ
        dpnp.random.seed(4)
        (child,) = dpnp.random.get_bit_generator().spawn(1)
        a = dpnp.random.rand(3, sycl_queue=dpctl.SyclQueue())
        b = RandomState(child).rand(3)
        assert not (dpnp.asnumpy(a) == dpnp.asnumpy(b)).any()

    def test_module_spawn_under_lock(self, monkeypatch):
        # a new queue's state and a child of the reseeded bit generator
        # spawn from the same seed sequence
        dpnp.random.seed(4)
        bg = dpnp.random.get_bit_generator()
        seq = bg.seed_seq
        held = []

        class _Seq:
            def spawn(self, n_children):
                held.append(_held_by_another_thread(bg.lock))
                return seq.spawn(n_children)

        iface = dpnp.random.dpnp_iface_random
        monkeypatch.setattr(iface, "_seed_source", _Seq())
        dpnp.random.rand(3, sycl_queue=dpctl.SyclQueue())
        assert held == [True]

    def test_reseed_under_lock(self):
        # a concurrent reseed could pair the state of one seed with the
        # seed sequence of the other
        from dpnp.random.dpnp_random_state import _reseed_in_place

        bg = dpnp.random.Philox4x3210(0)
        new = dpnp.random.Philox4x3210(5)
        held = []

        class _Seeded:
            @property
            def state(self):
                held.append(_held_by_another_thread(bg.lock))
                return new.state

            @property
            def seed_seq(self):
                held.append(_held_by_another_thread(bg.lock))
                return new.seed_seq

        _reseed_in_place(bg, _Seeded())
        assert held == [True, True]
        assert bg.state == new.state
        assert bg.seed_seq is new.seed_seq

    def test_module_seed_publishes_under_lock(self):
        # a concurrent seed() could publish the seed sequence of the other
        # seed
        iface = dpnp.random.dpnp_iface_random
        held = []

        class _PCG(dpnp.random.PCG64DXSM):
            @property
            def seed_seq(self):
                if self is bg:
                    held.append(
                        (
                            _held_by_another_thread(self.lock),
                            _held_by_another_thread(iface._random_states_lock),
                        )
                    )
                return super().seed_seq

        bg = _PCG(1)
        dpnp.random.set_bit_generator(bg)
        held.clear()
        dpnp.random.seed(5)
        assert held == [(True, True)]
        assert iface._seed_source is bg.seed_seq
        assert bg.state == _PCG(5).state

    class _OrderLock:
        """An RLock recording whether _random_states_lock was held when it
        was first taken, which deadlocks with a caller holding it, and
        calling `on_enter` then."""

        def __init__(self, on_enter=None):
            self._lock = threading.RLock()
            self._depth = 0
            self._on_enter = on_enter
            self.held = []

        def __enter__(self):
            if self._depth == 0:
                iface = dpnp.random.dpnp_iface_random
                self.held.append(
                    _held_by_another_thread(iface._random_states_lock)
                )
                if self._on_enter is not None:
                    self._on_enter()
            self._lock.acquire()
            self._depth += 1
            return self

        def __exit__(self, *exc):
            self._depth -= 1
            self._lock.release()

    @pytest.fixture
    def seed_source(self, monkeypatch):
        iface = dpnp.random.dpnp_iface_random
        monkeypatch.setattr(iface, "_seed_source", iface._seed_source)
        monkeypatch.setattr(iface, "_seed_source_lock", iface._seed_source_lock)
        return iface

    def test_module_seed_lock_order(self, monkeypatch, seed_source):
        bg = dpnp.random.PCG64DXSM(1)
        dpnp.random.set_bit_generator(bg)
        lock = self._OrderLock()
        monkeypatch.setattr(bg, "_lock", lock)
        dpnp.random.seed(5)
        assert lock.held == [False]

    def test_module_spawn_lock_order(self, seed_source):
        seed_source._seed_source = numpy.random.SeedSequence(4)
        seed_source._seed_source_lock = lock = self._OrderLock()
        dpnp.random.rand(3, sycl_queue=dpctl.SyclQueue())
        assert lock.held == [False]
        assert seed_source._seed_source.n_children_spawned == 1

    def test_module_spawn_after_concurrent_seed(self, seed_source):
        old = numpy.random.SeedSequence(4)
        new = numpy.random.SeedSequence(5)

        def _seed():
            seed_source._seed_source = new
            seed_source._seed_source_lock = threading.RLock()

        seed_source._seed_source = old
        seed_source._seed_source_lock = self._OrderLock(_seed)
        queue = dpctl.SyclQueue()
        a = dpnp.random.rand(3, sycl_queue=queue)
        assert (old.n_children_spawned, new.n_children_spawned) == (0, 1)
        (child,) = numpy.random.SeedSequence(5).spawn(1)
        b = RandomState(dpnp.random.Philox4x3210(child, sycl_queue=queue))
        assert_array_equal(a, b.rand(3))

    def test_module_state_made_concurrently(self, seed_source):
        queue = dpctl.SyclQueue()
        rs = RandomState(sycl_queue=queue)
        source = numpy.random.SeedSequence(4)

        def _make():
            seed_source._dpnp_random_states[queue] = rs

        seed_source._seed_source = source
        seed_source._seed_source_lock = self._OrderLock(_make)
        try:
            assert seed_source._get_random_state(sycl_queue=queue) is rs
        finally:
            seed_source._dpnp_random_states.pop(queue, None)
        assert source.n_children_spawned == 0

    def test_queue(self):
        queue = dpctl.SyclQueue()
        bg = dpnp.random.PCG64DXSM(1, sycl_queue=queue)
        dpnp.random.set_bit_generator(bg)
        assert dpnp.random.get_bit_generator(sycl_queue=queue) is bg
        assert dpnp.random.get_bit_generator() is not bg

        res = dpnp.random.random_sample(4, sycl_queue=queue)
        assert res.sycl_queue == queue
        gen = dpnp.random.Generator(dpnp.random.PCG64DXSM(1, sycl_queue=queue))
        assert_array_equal(res, gen.random(4))

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_class(self, xp):
        # NumPy keeps the class as its global bit generator after raising
        saved = numpy.random.get_bit_generator()
        bg_type = xp.random.PCG64DXSM
        try:
            assert_raises(ValueError, xp.random.set_bit_generator, bg_type)
        finally:
            numpy.random.set_bit_generator(saved)

    @pytest.mark.parametrize("bitgen", [None, 5, numpy.random.PCG64DXSM(1)])
    def test_not_a_bit_generator(self, bitgen):
        assert_raises(TypeError, dpnp.random.set_bit_generator, bitgen)


class TestBitGeneratorSeed:
    def test_random_state(self):
        bg = dpnp.random.PCG64DXSM(7)
        rs = RandomState(bg)
        assert str(rs) == "RandomState(PCG64DXSM)"
        assert rs.get_sycl_queue() == bg.sycl_queue
        ref = dpnp.random.Generator(dpnp.random.PCG64DXSM(7)).random(5)
        assert_array_equal(rs.random_sample(5), ref)

    def test_state(self):
        rs = RandomState(dpnp.random.PCG64DXSM(7))
        state = rs.get_state()
        assert state["bit_generator"] == "PCG64DXSM"
        a1 = rs.random_sample(5)
        rs.set_state(state)
        assert_array_equal(rs.random_sample(5), a1)
        philox_state = RandomState(7).get_state()
        assert_raises(ValueError, rs.set_state, philox_state)

    @pytest.mark.parametrize("xp", [dpnp, numpy])
    def test_reseed(self, xp):
        # only the legacy bit generator can be reseeded
        rs = xp.random.RandomState(xp.random.PCG64DXSM(7))
        assert_raises(TypeError, rs.seed, 3)

    @pytest.mark.parametrize("kw", ["device", "sycl_queue"])
    def test_queue_kwarg(self, kw):
        bg = dpnp.random.PCG64DXSM(7)
        queue = dpctl.SyclQueue()
        assert_raises(ValueError, RandomState, bg, **{kw: queue})


class TestQueue:
    @pytest.mark.parametrize("device", _all_devices(), ids=_device_id)
    def test_device(self, device):
        rs = RandomState(1, device=device)
        assert rs.get_sycl_device() == device
        res = rs.normal(size=5)
        assert res.sycl_device == device

    @pytest.mark.parametrize("device", _all_devices(), ids=_device_id)
    def test_sycl_queue(self, device):
        queue = dpctl.SyclQueue(device)
        rs = RandomState(1, sycl_queue=queue)
        assert rs.get_sycl_queue() == queue
        assert rs.normal(size=5).sycl_queue == queue

    @pytest.mark.parametrize("name, params, is_float", distributions)
    def test_device_independent(self, name, params, is_float):
        devices = _all_devices()
        if len(devices) < 2:
            pytest.skip("a single device")

        results = []
        for device in devices:
            rs = RandomState(1234, device=device)
            kw = {"dtype": dpnp.float32} if is_float else {}
            results.append(dpnp.asnumpy(getattr(rs, name)(*params, 64, **kw)))
        for dev, res in zip(devices[1:], results[1:]):
            if is_float:
                # the streams match, but the math functions of the devices
                # round differently, which e.g. vonmises amplifies
                assert_allclose(res, results[0], rtol=1e-3, atol=1e-5)
            elif dev.has_aspect_fp64 == devices[0].has_aspect_fp64:
                # the discrete samplers compute in float32 without fp64,
                # and a float rounding may rarely take a rejection sampler
                # down another path
                assert numpy.mean(res != results[0]) < 0.05

    def test_follows_param_queue(self):
        queue = dpctl.SyclQueue()
        lam = dpnp.asarray([1.0, 2.0], sycl_queue=queue)
        res = dpnp.random.poisson(lam)
        assert res.sycl_queue == queue

        x = dpnp.arange(5, sycl_queue=queue)
        assert dpnp.random.permutation(x).sycl_queue == queue
        assert dpnp.random.choice(x, 3).sycl_queue == queue

    def test_uniform_checks_queue_first(self):
        # the range check computes on the queue of the bounds
        low = dpnp.asarray([-numpy.inf], sycl_queue=dpctl.SyclQueue())
        assert_raises(ExecutionPlacementError, RandomState(0).uniform, low, 1.0)


class TestDistributions:
    @pytest.mark.parametrize("usm_type", list_of_usm_types)
    @pytest.mark.parametrize("name, params, is_float", distributions)
    def test_shape_dtype(self, name, params, is_float, usm_type):
        rs = RandomState(0)
        meth = getattr(rs, name)

        res = meth(*params, size=(3, 4), usm_type=usm_type)
        assert isinstance(res, dpnp.ndarray)
        assert res.shape == (3, 4)
        assert res.usm_type == usm_type
        if is_float:
            assert res.dtype == dpnp.default_float_type()
        else:
            assert res.dtype == dpnp.int64

        assert meth(*params).shape == ()
        assert meth(*params, size=0).shape == (0,)

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("name, params", float_distributions)
    def test_dtype(self, name, params, dtype):
        res = getattr(RandomState(0), name)(*params, size=5, dtype=dtype)
        assert res.dtype == dtype

    @pytest.mark.parametrize(
        "dtype", [dpnp.float16, dpnp.int32, dpnp.complex64, dpnp.bool]
    )
    @pytest.mark.parametrize("name, params", float_distributions)
    def test_bad_dtype(self, name, params, dtype):
        meth = getattr(RandomState(0), name)
        assert_raises(TypeError, meth, *params, size=5, dtype=dtype)

    @pytest.mark.parametrize("usm_type", ["", "unknown"])
    def test_bad_usm_type(self, usm_type):
        assert_raises(ValueError, RandomState().normal, usm_type=usm_type)

    @pytest.mark.parametrize("usm_type", list_of_usm_types)
    def test_multivariate_default_usm_type(self, usm_type):
        # the device parameters give the USM type, also where they are
        # converted on the host before Generator sees them
        rs = RandomState(0)
        alpha = dpnp.ones(3, usm_type=usm_type)
        assert rs.dirichlet(alpha).usm_type == usm_type
        n = dpnp.asarray(10, usm_type=usm_type)
        assert rs.multinomial(n, [0.5, 0.5]).usm_type == usm_type
        assert rs.multinomial(n, []).usm_type == usm_type

    @pytest.mark.parametrize("name, params, is_float", distributions)
    def test_moments(self, name, params, is_float):
        # the sample means agree with the ones of NumPy within six standard
        # deviations
        n = 2**16
        np_res = getattr(numpy.random.RandomState(0), name)(*params, n)
        if name == "tomaxint" and numpy.dtype("l").itemsize < 8:
            # NumPy draws C longs, which are 32-bit on Windows
            np_res = numpy.random.RandomState(0).randint(
                0, 2**63 - 1, n, dtype=numpy.int64
            )
        res = dpnp.asnumpy(getattr(RandomState(0), name)(*params, n))
        if name == "standard_cauchy":
            np_res, res = numpy.median(np_res), numpy.median(res)
            assert abs(res - np_res) < 0.05
            return
        tol = 6 * numpy.sqrt(np_res.var() / n + res.var() / n)
        assert abs(res.mean() - np_res.mean()) <= tol

    @pytest.mark.parametrize(
        "name, args",
        [
            ("dirichlet", ([1.0, 2.0, 3.0],)),
            ("multinomial", (10, [0.2, 0.3, 0.5])),
            ("multivariate_normal", ([0.0, 1.0], [[2.0, 0.5], [0.5, 1.0]])),
        ],
    )
    @pytest.mark.parametrize("size", [None, 4, (2, 3)])
    def test_multivariate_shape(self, name, args, size):
        np_res = getattr(numpy.random.RandomState(0), name)(*args, size)
        res = getattr(RandomState(0), name)(*args, size)
        assert res.shape == np_res.shape

    @pytest.mark.parametrize("name, params, is_float", distributions)
    def test_module_function(self, name, params, is_float):
        if name == "tomaxint":
            pytest.skip("not a module function")

        dpnp.random.seed(11)
        res = getattr(dpnp.random, name)(*params, size=5, usm_type="shared")
        assert res.usm_type == "shared"
        assert_array_equal(res, getattr(RandomState(11), name)(*params, 5))


class TestSize:
    @pytest.mark.parametrize(
        "size",
        [
            -1,
            (2, -1),
            2.0,
            (3.5, 2),
            numpy.array([[2]]),
        ],
    )
    def test_invalid(self, size):
        _assert_same_error(
            lambda: numpy.random.RandomState(0).uniform(size=size),
            lambda: RandomState(0).uniform(size=size),
        )

    @pytest.mark.parametrize(
        "size",
        [
            True,
            [True],
            numpy.bool_(True),
            numpy.array(True),
            numpy.array([True]),
        ],
    )
    def test_bool(self, size):
        if numpy_version() < "2.3.2":
            # older NumPy takes a bool size as an integer
            assert_raises(TypeError, RandomState(0).uniform, size=size)
        else:
            _assert_same_error(
                lambda: numpy.random.RandomState(0).uniform(size=size),
                lambda: RandomState(0).uniform(size=size),
            )

    @pytest.mark.parametrize(
        "size",
        [
            (numpy.int64(31), 63),
            (numpy.int64(31), numpy.int64(31)),
            numpy.array(1),
            numpy.array([2]),
            dpnp.array(3),
        ],
    )
    def test_castable_to_integer(self, size):
        res = RandomState().uniform(size=size)
        exp = numpy.random.RandomState().uniform(size=dpnp.asnumpy(size))
        assert res.shape == exp.shape

    @pytest.mark.parametrize("dims", [(), (5,), (10, 2, 7), (0,), (3, 0)])
    @pytest.mark.parametrize("name", ["rand", "randn"])
    def test_rand_dims(self, name, dims):
        res = getattr(RandomState(), name)(*dims)
        assert res.shape == dims

    @pytest.mark.parametrize("dims", [(2, -1), (3.5, 2)])
    @pytest.mark.parametrize("name", ["rand", "randn"])
    def test_rand_bad_dims(self, name, dims):
        _assert_same_error(
            lambda: getattr(numpy.random.RandomState(), name)(*dims),
            lambda: getattr(RandomState(), name)(*dims),
        )

    @pytest.mark.parametrize("dtype", float_dtypes)
    def test_rand_dtype(self, dtype):
        assert RandomState().rand(2, 3, dtype=dtype).dtype == dtype
        assert RandomState().randn(2, 3, dtype=dtype).dtype == dtype


class TestIntegers:
    @pytest.mark.parametrize(
        "dtype", get_all_dtypes(no_float16=True, no_none=True, no_complex=True)
    )
    def test_full_range(self, dtype):
        if dpnp.issubdtype(dtype, dpnp.floating):
            assert_raises(TypeError, RandomState().randint, 5, dtype=dtype)
            return

        info = numpy.iinfo(dtype) if dtype != dpnp.bool else None
        low, high = (0, 2) if info is None else (info.min, info.max + 1)
        res = RandomState(0).randint(low, high, size=2**12, dtype=dtype)
        assert res.dtype == dtype
        assert int(res.min()) >= low
        assert int(res.max()) < high
        assert len(numpy.unique(dpnp.asnumpy(res))) > 1

    def test_default_dtype(self):
        assert RandomState().randint(5).dtype == dpnp.int64
        assert RandomState().randint(5, dtype=int).dtype == dpnp.int64

    @pytest.mark.parametrize("low, high", [(2, 4), (-7, -1), (0.6, 6.78)])
    def test_bounds(self, low, high):
        res = dpnp.asnumpy(RandomState(0).randint(low, high, 2**12))
        exp = numpy.random.RandomState(0).randint(low, high, 2**12)
        # NumPy's default is a C long, which is int32 on Windows
        assert_equal(numpy.unique(res), numpy.unique(exp), strict=False)

    def test_one_bound(self):
        res = dpnp.asnumpy(RandomState(0).randint(5, size=2**12))
        assert_equal(numpy.unique(res), numpy.arange(5))

    def test_zero_range(self):
        res = RandomState(0).randint(-3, -2, size=100)
        assert (res == -3).all()

    def test_array_bounds(self):
        low = dpnp.asarray([0, 10])
        res = RandomState(0).randint(low, numpy.array([2, 12]), size=(64, 2))
        res = dpnp.asnumpy(res)
        assert_equal(numpy.unique(res[:, 0]), [0, 1])
        assert_equal(numpy.unique(res[:, 1]), [10, 11])

    @pytest.mark.parametrize(
        "args, kwargs",
        [
            ((-numpy.inf, 0), {}),
            ((0, numpy.inf), {}),
            ((1, 1), {}),
            ((5, 2), {}),
            ((-(2**31) - 1, 0), {"dtype": numpy.int32}),
            ((0, 2**31 + 1), {"dtype": numpy.int32}),
            ((0, 3), {"dtype": numpy.bool_}),
            ((5,), {"dtype": numpy.float64}),
            ((0,), {}),
            ((1, [0, 1]), {}),
            ((0, [0, 1]), {}),
            (([-1], 3), {"dtype": numpy.uint8}),
            (([0], 257), {"dtype": numpy.uint8}),
        ],
    )
    def test_errors(self, args, kwargs):
        _assert_same_error(
            lambda: numpy.random.RandomState().randint(*args, **kwargs),
            lambda: RandomState().randint(*args, **kwargs),
        )

    @pytest.mark.parametrize("xp", [dpnp, dpt])
    @pytest.mark.parametrize("dtype", ["i4", "i8"])
    def test_random_integers_device_high_at_max(self, dtype, xp):
        # high + 1 wrapped around in its type
        top = int(numpy.iinfo(dtype).max)
        high = xp.asarray(top, dtype=dtype, usm_type="host")
        with pytest.warns(DeprecationWarning):
            res = RandomState(0).random_integers(0, high, size=1000)
        assert res.usm_type == "host"
        res = dpnp.asnumpy(res)
        assert ((res >= 0) & (res <= top)).all()
        assert res.max() > top // 2

    @pytest.mark.parametrize(
        "high, values",
        [
            (numpy.array([127], dtype=numpy.int8), numpy.arange(1, 128)),
            (numpy.array([2.7]), [1, 2]),
        ],
        ids=["int8", "float64"],
    )
    def test_random_integers_host_array_high(self, high, values):
        # high + 1 wrapped around in int8; NumPy takes only a 0-d high
        with pytest.warns(DeprecationWarning):
            res = RandomState(0).random_integers(1, high, 2**12)
        assert_equal(numpy.unique(dpnp.asnumpy(res)), values, strict=False)

    def test_random_integers_none(self):
        with pytest.warns(DeprecationWarning):
            _assert_same_error(
                lambda: numpy.random.RandomState().random_integers(None),
                lambda: RandomState().random_integers(None),
            )

    @pytest.mark.parametrize("args", [(5,), (-2, 3)])
    def test_random_integers(self, args):
        with pytest.warns(DeprecationWarning) as np_warn:
            exp = numpy.random.RandomState(0).random_integers(*args, size=2**12)
        with pytest.warns(DeprecationWarning) as dp_warn:
            res = RandomState(0).random_integers(*args, size=2**12)
        assert str(dp_warn[0].message) == str(np_warn[0].message)
        assert dp_warn[0].filename == __file__
        assert res.dtype == dpnp.int64
        # NumPy returns C longs, which are int32 on Windows
        assert_equal(
            numpy.unique(dpnp.asnumpy(res)), numpy.unique(exp), strict=False
        )

    @pytest.mark.parametrize("args", [(5,), (-2, 3)])
    def test_random_integers_module_warning(self, args):
        with pytest.warns(DeprecationWarning, match="randint") as w:
            dpnp.random.random_integers(*args)
        assert len(w) == 1
        assert w[0].filename == __file__

    def test_tomaxint(self):
        res = RandomState(0).tomaxint(2**12)
        assert res.dtype == dpnp.int64
        assert (res >= 0).all()
        # the high bit is random too
        assert (res > 2**62).any()


class TestLegacy:
    """The behaviors of RandomState that differ from the ones of Generator."""

    nan = numpy.nan

    @pytest.mark.parametrize(
        "name, args",
        [
            ("uniform", (-numpy.inf, 0.0)),
            ("uniform", (0.0, numpy.inf)),
            ("uniform", (-1e308, 1e308)),
            ("uniform", ([-numpy.inf], [0.0])),
            ("uniform", ([0.0], nan)),
            ("normal", (0.0, -1.0)),
            ("normal", (0.0, -0.0)),
            ("exponential", ([-1.0],)),
            ("gamma", (1.0, -1.0)),
            ("chisquare", (0.0,)),
            ("beta", (0.0, 1.0)),
            ("wald", (1.0, 0.0)),
            ("triangular", (1.0, 0.0, 2.0)),
            ("vonmises", (0.0, -1.0)),
            ("poisson", (-1.0,)),
            ("poisson", (nan,)),
            ("poisson", (1e19,)),
            ("binomial", (-1, 0.5)),
            ("binomial", (5, 1.5)),
            ("binomial", (5, nan)),
            ("negative_binomial", (0.0, 0.5)),
            ("negative_binomial", (-1.0, 0.5)),
            ("negative_binomial", (1.0, 1.5)),
            ("negative_binomial", (1.0, nan)),
            ("negative_binomial", ([1.0], [nan])),
            ("geometric", (0.0,)),
            ("logseries", (1.0,)),
            ("zipf", (1.0,)),
            ("hypergeometric", (1, 2, 4)),
            ("hypergeometric", ([1], 2, 4)),
            ("hypergeometric", (-1, 5, 3)),
            ("hypergeometric", (5, -1, 3)),
            ("hypergeometric", (5, 3, 0)),
            ("hypergeometric", (5, 3, -1)),
            ("hypergeometric", ([5], [3], [0])),
            ("dirichlet", ([-1.0, 1.0],)),
            ("dirichlet", ([0.0, 1.0],)),
            ("multinomial", ([5], [0.5, 0.5])),
            ("multinomial", (numpy.array([5]), [0.5, 0.5])),
            # n is checked before an empty pvals returns
            ("multinomial", (-1, [])),
            ("multinomial", (numpy.array(-1), [])),
            ("multinomial", (2**63, [])),
            ("multinomial", (-(2**63) - 1, [])),
            ("multinomial", (2**100, [0.5, 0.5])),
            ("multinomial", (5, 0.5)),
            ("multinomial", (5, [[0.5, 0.5]])),
            ("multinomial", (5, [0.7, 0.7, 0.1])),
            ("multinomial", (-1, [0.2, 0.8])),
            ("multinomial", (5, [-0.1, 1.1])),
            ("multivariate_normal", ([[0.0, 0.0]], numpy.eye(2))),
            ("multivariate_normal", ([0.0, 0.0], numpy.eye(3))),
            (
                "multivariate_normal",
                ([0.0, 0.0], [[1.0, 2.0], [2.0, 1.0]], None, "raise"),
            ),
            ("permutation", (1.5,)),
            ("permutation", (numpy.zeros(()),)),
            ("choice", (0,)),
            ("choice", (-1,)),
            ("choice", (1.5,)),
            ("choice", ([],)),
            ("choice", ([[1, 2]],)),
            ("choice", (3, 4, False)),
            ("choice", (3, None, True, [0.5, 0.6, -0.1])),
            ("choice", (3, None, True, [0.5, 0.6, 0.1])),
            ("choice", (3, None, True, [0.5, nan, 0.5])),
            ("choice", (3, None, True, [0.5, 0.5])),
            ("choice", (3, None, True, [[0.5, 0.5, 0.0]])),
            ("choice", (3, 2, False, [1.0, 0.0, 0.0])),
            ("poisson", (None,)),
            ("normal", (0.0, None)),
            ("uniform", (None, 1.0)),
            ("negative_binomial", (None, 0.5)),
            ("exponential", ("x",)),
            ("multinomial", (None, [0.5, 0.5])),
            ("multinomial", ("5", [0.5, 0.5])),
            ("multinomial", (5, "x")),
        ],
    )
    @pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
    def test_same_error_as_numpy(self, name, args):
        _assert_same_error(
            lambda: getattr(numpy.random.RandomState(0), name)(*args),
            lambda: getattr(RandomState(0), name)(*args),
        )

    def test_unconstrained_device_param(self, monkeypatch):
        # loc has no constraint, so it is not converted for a check
        import dpnp.random._generator as gen

        def _converted(value):
            raise AssertionError("loc was converted")

        monkeypatch.setattr(gen, "_on_device", _converted)
        res = RandomState(0).normal(dpnp.arange(4), 1.0)
        assert res.shape == (4,)

    @pytest.mark.parametrize(
        "name", ["exponential", "pareto", "poisson", "normal", "logistic"]
    )
    def test_complex_device_param(self, name):
        x = numpy.array([1 + 1j], dtype=numpy.complex64)
        _assert_same_error(
            lambda: getattr(numpy.random.RandomState(0), name)(x),
            lambda: getattr(RandomState(0), name)(dpnp.asarray(x)),
        )

    @pytest.mark.parametrize(
        "name, args",
        [
            ("uniform", ("x", 2.0)),
            ("uniform", (0.0, "x")),
            ("triangular", ("x", 1.0, 2.0)),
            ("choice", (1, None, True, "x")),
            ("multinomial", (5, "x")),
            ("dirichlet", ("x",)),
        ],
    )
    def test_complex_device_checked_param(self, name, args):
        # the parameters checked on the device as arrays
        x = numpy.array([1 + 0j], dtype=numpy.complex64)
        np_args = [x if a == "x" else a for a in args]
        dp_args = [dpnp.asarray(x) if a == "x" else a for a in args]
        _assert_same_error(
            lambda: getattr(numpy.random.RandomState(0), name)(*np_args),
            lambda: getattr(RandomState(0), name)(*dp_args),
        )

    @pytest.mark.parametrize("dtype", [numpy.complex64, object])
    @pytest.mark.parametrize(
        "name, args", [("multinomial", (5, "x")), ("dirichlet", ("x",))]
    )
    def test_unsafe_host_param(self, name, args, dtype):
        # the cast comes before the check of the values
        x = numpy.array([-1, 0], dtype=dtype)
        args = [x if isinstance(a, str) else a for a in args]
        _assert_same_error(
            lambda: getattr(numpy.random.RandomState(0), name)(*args),
            lambda: getattr(RandomState(0), name)(*args),
        )

    @pytest.mark.parametrize("xp", [numpy, dpnp])
    def test_multinomial_0d_n(self, xp):
        # as NumPy, a 0-d array is an integer n
        res = RandomState(0).multinomial(xp.asarray(5), [0.5, 0.5])
        assert int(res.sum()) == 5

    @pytest.mark.parametrize(
        "name, args",
        [
            ("beta", ([1.0, -1.0], 1.0)),
            ("binomial", ([3, -1], 0.5)),
            ("binomial", (3, [0.5, 1.5])),
            ("exponential", ([1.0, -1.0],)),
            ("geometric", ([0.5, 0.0],)),
            ("logseries", ([0.5, 1.0],)),
            ("negative_binomial", ([1.0, 0.0], 0.5)),
            ("noncentral_f", (1.0, [1.0, 0.0], 1.0)),
            ("normal", (0.0, [1.0, -1.0])),
            ("poisson", ([1.0, 1e19],)),
            ("poisson", ([1.0, nan],)),
            ("standard_gamma", ([1.0, -1.0],)),
            ("zipf", ([2.0, 1.0],)),
            ("hypergeometric", ([3, -1], 3, 2)),
            ("hypergeometric", ([3, 1], 3, [2, 5])),
            ("hypergeometric", ([3, 1], 3, [2, 0])),
            ("triangular", ([0.0, 2.0], 1.0, 3.0)),
            ("triangular", ([0.0, 3.0], 3.0, 3.0)),
            # integers, which the check compares as floats, as NumPy
            ("triangular", ([2**60], [2**60 + 1], [2**60 + 2])),
            ("uniform", ([0.0, -numpy.inf], 1.0)),
            ("randint", ([0, 5], [3, 4])),
            ("randint", ([0, -1], 3, None, "uint8")),
            ("randint", (0, [3, 300], None, "uint8")),
            ("choice", (3, 2, True, [0.5, 0.5, 0.5])),
            ("choice", (3, 2, True, [0.5, -0.5, 1.0])),
            ("choice", (3, 2, True, [0.5, nan, 0.5])),
            ("choice", (3, 3, False, [0.5, 0.5, 0.0])),
            # a sum that wraps in uint64
            (
                "choice",
                (2, None, True, numpy.array([2**63, 2**63 + 1], "u8")),
            ),
            ("multinomial", (3, [0.5, 1.5])),
            ("multinomial", (3, [0.7, 0.7, 0.0])),
            ("dirichlet", ([1.0, 0.0],)),
        ],
    )
    def test_same_error_as_numpy_on_device(self, name, args):
        # unlike Generator, RandomState checks the parameters on the device
        dp_args = [
            dpnp.asarray(a) if isinstance(a, (list, numpy.ndarray)) else a
            for a in args
        ]
        _assert_same_error(
            lambda: getattr(numpy.random.RandomState(0), name)(*args),
            lambda: getattr(RandomState(0), name)(*dp_args),
        )

    def test_uniform_reversed(self):
        res = RandomState(0).uniform(2.0, 1.0, size=100)
        assert ((res > 1.0) & (res <= 2.0)).all()

    def test_uniform_overflow_float32(self):
        # the kernel subtracts the bounds in the sampling type
        rs = RandomState(0)
        args = (-3e38, 3e38)
        assert_raises(OverflowError, rs.uniform, *args, dtype=dpnp.float32)
        assert_raises(
            OverflowError,
            rs.uniform,
            dpnp.zeros(2, dtype=dpnp.float32),
            dpnp.full(2, 3e38, dtype=dpnp.float32) * 2,
            dtype=dpnp.float32,
        )

    @pytest.mark.skipif(not has_support_aspect64(), reason="no fp64")
    @pytest.mark.parametrize("on_device", [False, True])
    def test_uniform_range_float32_bounds(self, on_device):
        # the range of float32 bounds is finite in float64, as in NumPy
        low = numpy.full(3, -3e38, dtype=numpy.float32)
        high = numpy.full(3, 3e38, dtype=numpy.float32)
        if on_device:
            low, high = dpnp.asarray(low), dpnp.asarray(high)
        res = RandomState(0).uniform(low, high)
        assert res.dtype == dpnp.float64
        assert dpnp.isfinite(res).all()

    def test_negative_binomial_accepted(self):
        # NumPy's legacy checks allow p == 0 and a NaN n
        rs = RandomState(0)
        rs.negative_binomial(1.0, 0.0, size=4)
        rs.negative_binomial(self.nan, 0.5, size=4)

    def test_poisson_float32_lam_max_on_device(self):
        # without fp64, the bound was compared in float32, where it is 2**63
        import dpnp.random._generator as gen

        top = numpy.float32(2**63)
        below = numpy.nextafter(top, numpy.float32(0))
        lam = dpnp.asarray([below], dtype=dpnp.float32)
        gen._check_constraint(lam, "lam", gen._CONS_POISSON, False, True)
        with pytest.raises(ValueError, match="lam value too large"):
            RandomState(0).poisson(dpnp.asarray([top], dtype=dpnp.float32))

    def test_hypergeometric_limit(self):
        # unlike NumPy's legacy checks, the ones of Generator apply
        assert_raises(ValueError, RandomState().hypergeometric, 10**9, 1, 1)

    @pytest.mark.parametrize("module", ["generator", "random_state"])
    def test_multinomial_usm_ndarray_pvals(self, module):
        pvals = dpt.asarray([0.5, 0.5])
        if module == "generator":
            res = dpnp.random.default_rng(0).multinomial(10, pvals, size=4)
        else:
            res = RandomState(0).multinomial(10, pvals, size=4)
        assert (res.sum(axis=-1) == 10).all()

    @pytest.mark.parametrize("on_device", [False, True])
    def test_multinomial_float32_pvals(self, on_device):
        # above 1 only in float64, where NumPy sums
        if on_device and not has_support_aspect64():
            pytest.skip("no fp64")
        half = numpy.float32(0.5)
        pvals = numpy.array(
            [half, numpy.nextafter(half, 1), 0], dtype=numpy.float32
        )
        dp_pvals = dpnp.asarray(pvals) if on_device else pvals
        _assert_same_error(
            lambda: numpy.random.RandomState(0).multinomial(5, pvals),
            lambda: RandomState(0).multinomial(5, dp_pvals),
        )

    def test_multinomial_empty(self):
        res = RandomState(0).multinomial(5, [], size=3)
        exp = numpy.random.RandomState(0).multinomial(5, [], size=3)
        assert res.shape == exp.shape
        assert res.dtype == dpnp.int64

    def test_multinomial_float_n(self):
        res = RandomState(0).multinomial(5.7, [0.5, 0.5], size=10)
        assert (res.sum(axis=-1) == 5).all()

    def test_multinomial_int64_n(self):
        # NumPy takes n as a C long, so it overflows above 2**31 on Windows
        n = 2**40
        res = RandomState(0).multinomial(n, [0.5, 0.5], size=4)
        assert res.dtype == dpnp.int64
        assert (res.sum(axis=-1) == n).all()

    def test_dirichlet_nan(self):
        RandomState(0).dirichlet([self.nan, 1.0])

    def test_multivariate_normal_svd(self):
        cov = [[2.0, 1.0], [1.0, 2.0]]
        res = RandomState(0).multivariate_normal([1.0, -1.0], cov, 2**16)
        assert_allclose(dpnp.mean(res, axis=0), [1.0, -1.0], atol=0.05)
        assert_allclose(numpy.cov(dpnp.asnumpy(res).T), cov, atol=0.05)

    def test_not_positive_semidefinite_warns(self):
        cov = [[1.0, 2.0], [2.0, 1.0]]
        with pytest.warns(RuntimeWarning, match="positive-semidefinite") as w:
            RandomState(0).multivariate_normal([0.0, 0.0], cov)
        assert w[0].filename == __file__
        with pytest.warns(RuntimeWarning, match="positive-semidefinite") as w:
            dpnp.random.multivariate_normal([0.0, 0.0], cov)
        assert w[0].filename == __file__


class TestPermutations:
    @pytest.mark.parametrize(
        "dtype", get_all_dtypes(no_bool=True, no_none=True, no_complex=True)
    )
    def test_shuffle(self, dtype):
        x = dpnp.arange(10, dtype=dtype)
        RandomState(0).shuffle(x)
        assert not (x == dpnp.arange(10, dtype=dtype)).all()
        assert_array_equal(dpnp.sort(x), dpnp.arange(10, dtype=dtype))

    def test_shuffle_reproducible(self):
        x1 = dpnp.arange(10)
        x2 = dpnp.arange(10)
        RandomState(4).shuffle(x1)
        RandomState(4).shuffle(x2)
        assert_array_equal(x1, x2)

    def test_shuffle_rows(self):
        x = dpnp.arange(20).reshape(10, 2)
        RandomState(0).shuffle(x)
        x = dpnp.asnumpy(x)
        assert (x[:, 1] - x[:, 0] == 1).all()
        assert_array_equal(numpy.sort(x[:, 0]), numpy.arange(0, 20, 2))

    @pytest.mark.parametrize(
        "x", [[1, 2, 3], numpy.arange(3)], ids=["list", "numpy.ndarray"]
    )
    def test_shuffle_not_dpnp_array(self, x):
        # unlike NumPy, only a dpnp.ndarray is shuffled, like in CuPy
        assert_raises(TypeError, RandomState().shuffle, x)

    def test_permutation_int(self):
        res = RandomState(0).permutation(10)
        assert res.dtype == dpnp.int64
        assert_array_equal(dpnp.sort(res), dpnp.arange(10))

    def test_permutation_array(self):
        x = dpnp.arange(20).reshape(10, 2)
        res = RandomState(0).permutation(x)
        assert_array_equal(x, dpnp.arange(20).reshape(10, 2))
        assert_array_equal(dpnp.sort(res[:, 0]), dpnp.arange(0, 20, 2))

    def test_choice(self):
        res = RandomState(0).choice(5, 2**12)
        assert_equal(numpy.unique(dpnp.asnumpy(res)), numpy.arange(5))

        res = RandomState(0).choice(5, 5, replace=False)
        assert_array_equal(dpnp.sort(res), dpnp.arange(5))

        res = RandomState(0).choice(5, 2**12, p=[0.0, 0.5, 0.0, 0.5, 0.0])
        assert_equal(numpy.unique(dpnp.asnumpy(res)), [1, 3])

    def test_bytes(self):
        res = RandomState(0).bytes(13)
        assert isinstance(res, bytes)
        assert len(res) == 13
