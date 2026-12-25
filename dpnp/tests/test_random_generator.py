import functools
import math
import threading

import dpctl
import dpctl.utils as dpu
import numpy
import pytest
from numpy.testing import (
    assert_allclose,
    assert_array_equal,
    assert_equal,
    assert_raises,
    assert_raises_regex,
)

import dpnp
import dpnp.libtensor._rng_impl as ri
import dpnp.tensor as dpt
from dpnp.random import (
    PCG64DXSM,
    Generator,
    MRG32k3a,
    Philox4x3210,
    default_rng,
)
from dpnp.random._generator import _repeats_along_samples

from .helper import get_float_dtypes, has_support_aspect64, numpy_version

float_dtypes = get_float_dtypes(no_float16=True)
integer_dtypes = [
    numpy.bool_,
    numpy.int8,
    numpy.uint8,
    numpy.int16,
    numpy.uint16,
    numpy.int32,
    numpy.uint32,
    numpy.int64,
    numpy.uint64,
]

# the number of output elements each work-item of a kernel produces, with
# Philox4x3210, PCG64DXSM and MRG32k3a
ITEMS_PER_WORK_ITEM = 8
PCG_ITEMS_PER_WORK_ITEM = 32
MRG_ITEMS_PER_WORK_ITEM = 128

MASK32 = 0xFFFFFFFF


def _philox4x32x10(key, counter):
    """Reference Philox4x32-10 (Salmon et al., 2011) for one counter."""

    k0, k1 = key & MASK32, key >> 32
    c = [(counter >> (32 * i)) & MASK32 for i in range(4)]
    for r in range(10):
        if r:
            k0 = (k0 + 0x9E3779B9) & MASK32
            k1 = (k1 + 0xBB67AE85) & MASK32
        p0 = 0xD2511F53 * c[0]
        p1 = 0xCD9E8D57 * c[2]
        c = [
            (p1 >> 32) ^ c[1] ^ k0,
            p1 & MASK32,
            (p0 >> 32) ^ c[3] ^ k1,
            p0 & MASK32,
        ]
    return c


def _reference_raw(key, counter, n):
    """The expected output of Philox4x3210.random_raw(n)."""

    n_wi = -(-n // ITEMS_PER_WORK_ITEM)
    res = numpy.empty(n, dtype=numpy.uint64)
    for w in range(n_wi):
        stream = []
        block = (counter + (w << 64)) & ((1 << 128) - 1)
        for i in range(w, n, n_wi):
            while len(stream) < 2:
                stream.extend(_philox4x32x10(key, block))
                block = (block + 1) & ((1 << 128) - 1)
            hi, lo = stream.pop(0), stream.pop(0)
            res[i] = (hi << 32) | lo
    return res


MRG_M1 = 2**32 - 209
MRG_M2 = 2**32 - 22853
MRG_A1 = ((0, 1, 0), (0, 0, 1), (MRG_M1 - 810728, 1403580, 0))
MRG_A2 = ((0, 1, 0), (0, 0, 1), (MRG_M2 - 1370589, 0, 527612))


def _mrg32k3a_values(s1, s2):
    """
    Reference MRG32k3a (L'Ecuyer, 1999): the values in [1, m1] from the
    state (s1, s2), as the oneMKL host API gives them.

    """

    x, y = list(s1), list(s2)
    while True:
        xn = (1403580 * x[1] - 810728 * x[0]) % MRG_M1
        yn = (527612 * y[2] - 1370589 * y[0]) % MRG_M2
        x = [x[1], x[2], xn]
        y = [y[1], y[2], yn]
        yield (xn - yn) % MRG_M1 or MRG_M1


def _mrg_skip(a, v, m, k):
    """The state `v` of a component with transition `a` after `k` steps."""

    def mul(a, b):
        return [
            [sum(a[i][t] * b[t][j] for t in range(3)) % m for j in range(3)]
            for i in range(3)
        ]

    p = [[int(i == j) for j in range(3)] for i in range(3)]
    while k:
        if k & 1:
            p = mul(p, a)
        a = mul(a, a)
        k >>= 1
    return [sum(p[i][t] * v[t] for t in range(3)) % m for i in range(3)]


def _mrg_reference_raw(s1, s2, n):
    """The expected output of MRG32k3a.random_raw(n) from state (s1, s2)."""

    def word(r):
        v = r - 1
        return v + ((v * 209) >> 32)

    n_wi = -(-n // MRG_ITEMS_PER_WORK_ITEM)
    res = numpy.empty(n, dtype=numpy.uint64)
    for w in range(n_wi):
        k = w << 76
        values = _mrg32k3a_values(
            _mrg_skip(MRG_A1, s1, MRG_M1, k), _mrg_skip(MRG_A2, s2, MRG_M2, k)
        )
        for i in range(w, n, n_wi):
            hi, lo = word(next(values)), word(next(values))
            res[i] = (hi << 32) | lo
    return res


def _held_by_another_thread(lock):
    """Whether `lock` is held, tried from a thread other than the caller."""

    held = []

    def _try():
        if lock.acquire(blocking=False):
            lock.release()
            held.append(False)
        else:
            held.append(True)

    t = threading.Thread(target=_try)
    t.start()
    t.join()
    return held[0]


def _all_devices():
    return [
        d for d in dpctl.get_devices() if d.device_type.name in ("cpu", "gpu")
    ]


class TestPhilox4x3210:
    @pytest.mark.parametrize("n", [1, 7, 8, 9, 100])
    @pytest.mark.parametrize(
        "counter", [0, 5, (1 << 64) - 1, (3 << 64) + 2, (1 << 128) - 2]
    )
    def test_known_answer(self, n, counter):
        key = 0x0123456789ABCDEF
        bg = Philox4x3210(key=key, counter=counter)
        res = bg.random_raw(n)
        assert res.dtype == dpnp.uint64
        assert_array_equal(res, _reference_raw(key, counter, n))

    def test_state_advance(self):
        bg = Philox4x3210(1234)
        state = bg.state
        assert state["bit_generator"] == "Philox4x3210"
        assert state["state"]["counter"] == 0

        bg.random_raw(17)
        assert bg.state["state"]["counter"] == 3 << 64
        bg.random_raw(output=False)
        assert bg.state["state"]["counter"] == 4 << 64

        # an empty draw does not advance the state
        bg.random_raw((0, 5))
        assert bg.state["state"]["counter"] == 4 << 64

    def test_state_roundtrip(self):
        bg = Philox4x3210(42)
        bg.random_raw(10)
        state = bg.state
        a = bg.random_raw(50)
        bg.state = state
        b = bg.random_raw(50)
        assert_array_equal(a, b)

    def test_state_errors(self):
        bg = Philox4x3210(42)
        assert_raises(TypeError, setattr, bg, "state", 1)
        assert_raises(
            ValueError, setattr, bg, "state", {"bit_generator": "PCG64"}
        )
        assert_raises(
            ValueError,
            setattr,
            bg,
            "state",
            {
                "bit_generator": "Philox4x3210",
                "state": {"key": -1, "counter": 0},
            },
        )

    def test_seed_and_key(self):
        assert_raises(ValueError, Philox4x3210, 1, key=1)
        assert_raises(ValueError, Philox4x3210, key=1 << 64)
        assert_raises(ValueError, Philox4x3210, counter=-1)

    def test_seed_sequence(self):
        ss = numpy.random.SeedSequence(7)
        bg = Philox4x3210(ss)
        assert bg.seed_seq is ss
        key = int(ss.generate_state(1, numpy.uint64)[0])
        assert bg.state["state"]["key"] == key
        assert Philox4x3210(7).state["state"]["key"] == key

    def test_spawn(self):
        bg = Philox4x3210(5)
        children = bg.spawn(2)
        keys = {c.state["state"]["key"] for c in children}
        keys.add(bg.state["state"]["key"])
        assert len(keys) == 3
        for c in children:
            assert c.sycl_queue == bg.sycl_queue

    def test_base_class(self):
        assert_raises(TypeError, dpnp.random.BitGenerator)

        class _Bare(dpnp.random.BitGenerator):
            pass

        bg = _Bare(0)
        with pytest.raises(NotImplementedError):
            _ = bg.state
        assert_raises(
            NotImplementedError,
            bg._launch,
            ri._random_raw,
            numpy.dtype(numpy.uint64),
            8,
        )

    def test_seed_dpnp_array(self):
        seed = [1, 2, 3]
        bg = Philox4x3210(dpnp.array(seed))
        assert bg.state == Philox4x3210(seed).state

    def test_repr_and_device(self):
        bg = Philox4x3210(0)
        assert str(bg) == "Philox4x3210"
        assert repr(bg) == f"Philox4x3210 at 0x{id(bg):X}"
        assert bg.sycl_device == bg.sycl_queue.sycl_device

    def test_lock_is_reentrant(self):
        bg = Philox4x3210(1)

        def _use_state():
            with bg.lock:
                bg.state = bg.state

        t = threading.Thread(target=_use_state, daemon=True)
        t.start()
        t.join(timeout=10)
        assert not t.is_alive()

    def test_launch_takes_key_under_lock(self):
        bg = Philox4x3210(key=5, counter=0)

        class _SwapKeyOnRelease:
            """A lock after whose release another thread sets a new key."""

            def __init__(self):
                self._lock = threading.RLock()

            def __enter__(self):
                self._lock.acquire()

            def __exit__(self, *args):
                self._lock.release()
                bg._key = 6

        bg._lock = _SwapKeyOnRelease()
        seed, counter_lo, counter_hi = bg._launch(
            ri._random_raw, numpy.dtype(numpy.uint64), 8
        )
        assert (seed, counter_lo, counter_hi) == ([5], 0, 0)

    @pytest.mark.parametrize("size", [-8, (2, -8), 2.0, True])
    def test_random_raw_bad_size(self, size):
        bg = Philox4x3210(1)
        bg.random_raw(8)
        state = bg.state

        # NumPy raises only with output=True
        np_bg = numpy.random.Philox(1)
        for output in (True, False):
            _assert_same_error(
                lambda: np_bg.random_raw(size),
                lambda: bg.random_raw(size, output=output),
            )
            assert bg.state == state

    def test_random_raw_skip_large(self):
        # the number of values does not fit in 64 bits
        bg = Philox4x3210(key=1, counter=0)
        bg.random_raw((3**30, 3**30), output=False)
        n_blocks = -(-math.prod((3**30, 3**30)) // ITEMS_PER_WORK_ITEM)
        expected = (n_blocks << 64) & ((1 << 128) - 1)
        assert bg.state["state"]["counter"] == expected

    def test_spawn_under_lock(self):
        # SeedSequence.spawn counts the children without a lock
        bg = Philox4x3210(1)
        seq = bg.seed_seq
        held = []

        class _Seq:
            def spawn(self, n_children):
                held.append(_held_by_another_thread(bg.lock))
                return seq.spawn(n_children)

        bg._seed_seq = _Seq()
        assert len(bg.spawn(2)) == 2
        assert held == [True]

    def test_spawn_with_key(self):
        # as in NumPy, a bit generator given its key has no seed sequence
        bg = Philox4x3210(key=5)
        assert bg.seed_seq is None
        assert_raises_regex(
            TypeError, "does not implement spawning", bg.spawn, 1
        )
        assert_raises(TypeError, default_rng(bg).spawn, 1)

    def test_float32_normal_reference(self):
        # float32 normals take u1 from a whole 32-bit word; at this counter
        # elements 8 and 12 come from the word 6, deep in the tail
        key, counter, n = 0x0123456789ABCDEF, 14589945, 32
        res = Generator(Philox4x3210(key=key, counter=counter))
        res = res.standard_normal(n, dtype=dpnp.float32)

        n_wi = n // ITEMS_PER_WORK_ITEM
        expected = numpy.empty(n)
        for w in range(n_wi):
            block = counter + (w << 64)
            words = []
            for _ in range(ITEMS_PER_WORK_ITEM // 4):
                words.extend(_philox4x32x10(key, block))
                block += 1
            for k in range(0, ITEMS_PER_WORK_ITEM, 2):
                u1 = (numpy.float32(words[k]) + numpy.float32(0.5)) * (
                    numpy.float32(2.0**-32)
                )
                u2 = (words[k + 1] >> 8) * 2.0**-24
                r = numpy.sqrt(-2 * numpy.log(numpy.float64(u1)))
                expected[w + k * n_wi] = r * numpy.sin(2 * numpy.pi * u2)
                expected[w + (k + 1) * n_wi] = r * numpy.cos(2 * numpy.pi * u2)
        expected = expected.astype(numpy.float32)
        assert_allclose(res, expected, rtol=1e-5, atol=1e-6)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_float64_reference(self):
        # as in NumPy, a double takes the high 53 bits of a 64-bit value
        key, counter, n = 0x0123456789ABCDEF, 14589945, 32
        u = (_reference_raw(key, counter, n) >> 11) * 2.0**-53
        rng = Generator(Philox4x3210(key=key, counter=counter))
        assert_array_equal(rng.random(n, dtype=dpnp.float64), u)

        # work-item w draws its pairs (u1, u2) from its values w + j * n_wi
        n_wi = n // ITEMS_PER_WORK_ITEM
        u = u.reshape(ITEMS_PER_WORK_ITEM, n_wi)
        r = numpy.sqrt(-2 * numpy.log(1 - u[0::2]))
        expected = numpy.empty_like(u)
        expected[0::2] = r * numpy.sin(2 * numpy.pi * u[1::2])
        expected[1::2] = r * numpy.cos(2 * numpy.pi * u[1::2])
        rng = Generator(Philox4x3210(key=key, counter=counter))
        res = rng.standard_normal(n, dtype=dpnp.float64)
        assert_allclose(res, expected.ravel(), rtol=1e-12, atol=1e-13)

    def test_param_overlaps_result(self):
        x = dpnp.get_usm_ndarray(dpnp.zeros(9, dtype=dpnp.float32))
        q = x.sycl_queue
        engine = int(ri.engine_id.philox4x32x10)
        _manager = dpu.SequentialOrderManager[q]

        assert_raises_regex(
            ValueError,
            "overlap",
            ri._normal,
            q,
            engine,
            [1],
            0,
            0,
            [x[:-1], 1.0],
            x[1:],
            depends=_manager.submitted_events,
        )
        # a smaller parameter is read by many work-items
        assert_raises_regex(
            ValueError,
            "overlap",
            ri._normal,
            q,
            engine,
            [1],
            0,
            0,
            [x[:3], 1.0],
            x,
            depends=_manager.submitted_events,
        )

        # an exact alias is safe, as every element is read before written
        ht_ev, ev = ri._normal(
            q, engine, [1], 0, 0, [x, 1.0], x, depends=_manager.submitted_events
        )
        _manager.add_event_pair(ht_ev, ev)
        assert dpnp.isfinite(dpnp.asarray(x)).all()

    @pytest.mark.parametrize("param_size", [0, 2, 4])
    def test_param_size_not_dividing_result(self, param_size):
        p = dpnp.get_usm_ndarray(dpnp.zeros(param_size, dtype=dpnp.float32))
        res = dpnp.get_usm_ndarray(dpnp.empty(9, dtype=dpnp.float32))
        q = res.sycl_queue
        assert_raises_regex(
            ValueError,
            "size dividing",
            ri._normal,
            q,
            int(ri.engine_id.philox4x32x10),
            [1],
            0,
            0,
            [p, 1.0],
            res,
            depends=dpu.SequentialOrderManager[q].submitted_events,
        )


class TestPCG64DXSM:
    @staticmethod
    def _pair(seed):
        bg = PCG64DXSM(seed)
        ref = numpy.random.PCG64DXSM(seed)
        assert bg.state == ref.state
        return bg, ref

    @pytest.mark.parametrize("seed", [0, 1234, (1 << 70) + 5])
    @pytest.mark.parametrize("n", [0, 1, 7, 8, 9, 100, 1001])
    def test_random_raw(self, seed, n):
        bg, ref = self._pair(seed)
        assert_array_equal(dpnp.asnumpy(bg.random_raw(n)), ref.random_raw(n))
        assert bg.state == ref.state

        bg.random_raw(n, output=False)
        ref.random_raw(n, output=False)
        assert bg.state == ref.state

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("n", [1, 5, 8, 17, 1000])
    def test_random(self, dtype, n):
        bg, ref = self._pair(3)
        rng, ref_rng = Generator(bg), numpy.random.Generator(ref)
        for _ in range(3):
            res = rng.random(n, dtype=dtype)
            assert_array_equal(res, ref_rng.random(n, dtype))
            assert bg.state == ref.state

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 required")
    def test_uniform(self):
        bg, ref = self._pair(4)
        rng, ref_rng = Generator(bg), numpy.random.Generator(ref)
        res = rng.uniform(-3.0, 7.5, 1001)
        assert_array_equal(res, ref_rng.uniform(-3.0, 7.5, 1001))

        low = numpy.arange(10.0)
        res = rng.uniform(dpnp.asarray(low), 20.0, (3, 10))
        assert_array_equal(res, ref_rng.uniform(low, 20.0, (3, 10)))
        assert bg.state == ref.state

    def test_bytes(self):
        bg, ref = self._pair(5)
        rng, ref_rng = Generator(bg), numpy.random.Generator(ref)
        for length in [0, 1, 3, 4, 5, 13, -1, -3, -5, 1000]:
            assert rng.bytes(length) == ref_rng.bytes(length)
            assert bg.state == ref.state

    @pytest.mark.parametrize("seed", range(5))
    def test_mixed_calls(self, seed):
        bg, ref = self._pair(seed)
        rng, ref_rng = Generator(bg), numpy.random.Generator(ref)
        sizes = numpy.random.default_rng(seed).integers(0, 40, size=20).tolist()
        for i, n in enumerate(sizes):
            kind = i % 4
            if kind == 0:
                res, exp = bg.random_raw(n), ref.random_raw(n)
            elif kind == 1:
                res = rng.random(n, dtype=dpnp.float32)
                exp = ref_rng.random(n, dtype=numpy.float32)
            elif kind == 2:
                res, exp = rng.bytes(n), ref_rng.bytes(n)
            else:
                bg.advance(n)
                ref.advance(n)
                res = exp = None
            if res is not None and not isinstance(res, bytes):
                res = dpnp.asnumpy(res)
            assert_array_equal(res, exp)
            assert bg.state == ref.state

    def test_rejection_sampler_streams(self):
        # work-item w of a sampler whose draws vary draws from the stream
        # advanced w * 2**64 steps, and the state advances n_wi * 2**64
        bg, ref = self._pair(6)
        rng = Generator(bg)
        rng.random(1, dtype=dpnp.float32)
        state = bg.state

        n_wi = 5
        res = rng.integers(0, 1000, size=n_wi * PCG_ITEMS_PER_WORK_ITEM)
        exp = numpy.empty(n_wi * PCG_ITEMS_PER_WORK_ITEM, dtype=numpy.int64)
        for w in range(n_wi):
            ref.state = state
            ref_rng = numpy.random.Generator(ref.advance(w << 64))
            exp[w::n_wi] = ref_rng.integers(0, 1000, PCG_ITEMS_PER_WORK_ITEM)
        assert_array_equal(res, exp)

        ref.state = state
        advanced = ref.advance(n_wi << 64).state
        assert bg.state["state"] == advanced["state"]
        assert bg.state["has_uint32"] == state["has_uint32"] == 1
        assert bg.state["uinteger"] == state["uinteger"]

    def test_sequential_samplers(self):
        # the samplers drawing the stream in order, as the extension says
        u4, u8 = numpy.dtype(numpy.uint32), numpy.dtype(numpy.uint64)
        f4, f8 = numpy.dtype(numpy.float32), numpy.dtype(numpy.float64)
        assert ri.halves_per_item == {
            "_random_raw": {u4: 1, u8: 2},
            "_uniform": {f4: 1, f8: 2},
            "_permutation_keys": {u4: 1, u8: 2},
        }

    def test_jumped_streams_differ(self):
        # the streams of jumped() never meet the work-item streams
        bg = PCG64DXSM(7)
        child = bg.jumped()
        a = dpnp.asnumpy(Generator(bg).integers(0, 2**62, 4000))
        b = dpnp.asnumpy(Generator(child).integers(0, 2**62, 4000))
        assert numpy.intersect1d(a, b).size == 0

    def test_state_exchange(self):
        ref = numpy.random.PCG64DXSM(8)
        numpy.random.Generator(ref).random(3, dtype=numpy.float32)
        bg = PCG64DXSM()
        bg.state = ref.state
        assert bg.state == ref.state
        assert_array_equal(dpnp.asnumpy(bg.random_raw(9)), ref.random_raw(9))

        ref.state = bg.state
        assert_array_equal(dpnp.asnumpy(bg.random_raw(9)), ref.random_raw(9))

    def test_advance_jumped(self):
        bg, ref = self._pair(9)
        bg.random_raw(3)
        ref.random_raw(3)
        assert bg.advance(12345) is bg
        ref.advance(12345)
        assert bg.state == ref.state

        jumped = bg.jumped(3)
        assert jumped is not bg
        assert jumped.state == ref.jumped(3).state
        assert jumped.sycl_queue == bg.sycl_queue
        assert bg.state == ref.state

    def test_state_errors(self):
        bg = PCG64DXSM(42)
        ref = numpy.random.PCG64DXSM(42)
        for state in (1, {"bit_generator": "PCG64"}):
            _assert_same_error(
                lambda: setattr(ref, "state", state),
                lambda: setattr(bg, "state", state),
            )

        # the messages differ by the platform and the Cython version
        inc = ref.state["state"]["inc"]
        bad = {
            "uinteger": [-1, 2**32, 2**64, "1", None, numpy.nan],
            "has_uint32": [2**31, -(2**31) - 1, 2**63, -(2**63) - 1, "1"],
            "state": [
                {"state": 2**128, "inc": inc},
                {"state": -1, "inc": inc},
                {"state": "1", "inc": inc},
                {"state": 1, "inc": 2**128},
                {"state": 1},
            ],
        }
        for key, values in bad.items():
            for v in values:
                state = dict(ref.state, **{key: v})
                _assert_same_error(
                    lambda: setattr(ref, "state", state),
                    lambda: setattr(bg, "state", state),
                )
        # a failed setter leaves the state as it was
        assert bg.state == PCG64DXSM(42).state

    def test_subclass_state(self):
        # NumPy's setter takes only the name PCG64DXSM
        def _subclass(base):
            return type("MyPCG", (base,), {})

        bg = _subclass(PCG64DXSM)(9)
        ref = _subclass(numpy.random.PCG64DXSM)(9)
        assert bg.state == ref.state
        assert bg.jumped(2).state == ref.jumped(2).state
        ref.advance(5)
        bg.state = ref.state
        assert bg.state == ref.state
        res = Generator(bg).random(3, dtype=dpnp.float32)
        exp = numpy.random.Generator(ref).random(3, dtype=numpy.float32)
        assert_array_equal(res, exp)
        for state in (1, PCG64DXSM(9).state):
            _assert_same_error(
                lambda: setattr(ref, "state", state),
                lambda: setattr(bg, "state", state),
            )

    def test_state_has_uint32(self):
        # NumPy takes any nonzero has_uint32 as true
        ref = numpy.random.PCG64DXSM(43)
        state = dict(ref.state, has_uint32=-1, uinteger=12345)
        ref.state = state
        bg = PCG64DXSM()
        bg.state = state
        assert bg.state["has_uint32"] == 1
        res = Generator(bg).random(3, dtype=dpnp.float32)
        exp = numpy.random.Generator(ref).random(3, dtype=numpy.float32)
        assert_array_equal(res, exp)

    def test_spawn(self):
        children = PCG64DXSM(5).spawn(2)
        ref = numpy.random.PCG64DXSM(5).spawn(2)
        for c, r in zip(children, ref):
            assert c.state == r.state


class TestMRG32k3a:
    @staticmethod
    def _with_state(s1, s2):
        bg = MRG32k3a()
        bg.state = {"bit_generator": "MRG32k3a", "state": {"s1": s1, "s2": s2}}
        return bg

    # 128 * 300 + 1 values take work-items up to 0x12C, which use every
    # part of the substream jump
    @pytest.mark.parametrize("n", [1, 127, 128, 129, 2000, 128 * 300 + 1])
    @pytest.mark.parametrize(
        "s1, s2",
        [
            ([12345] * 3, [12345] * 3),
            ([0, 0, 1], [MRG_M2 - 1, 0, 0]),
            ([MRG_M1 - 1] * 3, [MRG_M2 - 1] * 3),
        ],
    )
    def test_known_answer(self, n, s1, s2):
        res = self._with_state(s1, s2).random_raw(n)
        assert res.dtype == dpnp.uint64
        assert_array_equal(res, _mrg_reference_raw(s1, s2, n))

    def test_state_advance(self):
        bg = MRG32k3a(1234)
        state = bg.state
        assert state["bit_generator"] == "MRG32k3a"
        s1, s2 = state["state"]["s1"], state["state"]["s2"]

        # a draw of 257 values takes 3 substreams
        bg.random_raw(257)
        bg.random_raw(output=False)
        k = 4 << 76
        assert bg.state["state"] == {
            "s1": _mrg_skip(MRG_A1, s1, MRG_M1, k),
            "s2": _mrg_skip(MRG_A2, s2, MRG_M2, k),
        }

        # an empty draw does not advance the state
        state = bg.state
        bg.random_raw((0, 5))
        assert bg.state == state

    def test_state_roundtrip(self):
        bg = MRG32k3a(42)
        bg.random_raw(10)
        state = bg.state
        a = bg.random_raw(50)
        bg.state = state
        b = bg.random_raw(50)
        assert_array_equal(a, b)

    @pytest.mark.parametrize(
        "s1, s2",
        [
            ([1, 2], [1, 2, 3]),
            ([1, 2, 3], [1, 2, 3, 4]),
            ([0, 0, 0], [1, 2, 3]),
            ([1, 2, 3], [0, 0, 0]),
            ([MRG_M1, 2, 3], [1, 2, 3]),
            ([1, 2, 3], [MRG_M2, 2, 3]),
            ([-1, 2, 3], [1, 2, 3]),
        ],
    )
    def test_state_value_errors(self, s1, s2):
        assert_raises(ValueError, self._with_state, s1, s2)

    def test_state_errors(self):
        bg = MRG32k3a(42)
        assert_raises(TypeError, setattr, bg, "state", 1)
        assert_raises(
            ValueError, setattr, bg, "state", {"bit_generator": "Philox4x3210"}
        )
        assert_raises(TypeError, self._with_state, 1, [1, 2, 3])
        assert_raises(TypeError, self._with_state, [1.5, 2, 3], [1, 2, 3])

    def test_seed_sequence(self):
        ss = numpy.random.SeedSequence(7)
        bg = MRG32k3a(ss)
        assert bg.seed_seq is ss
        words = [int(w) for w in ss.generate_state(6, numpy.uint64)]
        assert bg.state["state"] == {
            "s1": [1 + w % (MRG_M1 - 1) for w in words[:3]],
            "s2": [1 + w % (MRG_M2 - 1) for w in words[3:]],
        }
        assert MRG32k3a(7).state == bg.state

    def test_spawn(self):
        bg = MRG32k3a(5)
        children = bg.spawn(2)
        states = {str(c.state) for c in children}
        states.add(str(bg.state))
        assert len(states) == 3
        for c in children:
            assert c.sycl_queue == bg.sycl_queue

    @pytest.mark.parametrize(
        "name, params, mean, var",
        [
            ("random", (), 0.5, 1 / 12),
            ("standard_normal", (), 0.0, 1.0),
            ("standard_exponential", (), 1.0, 1.0),
            ("standard_gamma", (0.5,), 0.5, 0.5),
            ("integers", (0, 10), 4.5, 99 / 12),
            ("poisson", (3.0,), 3.0, 3.0),
            ("binomial", (20, 0.3), 6.0, 4.2),
        ],
    )
    def test_moments(self, name, params, mean, var):
        n = 10**6
        res = getattr(Generator(MRG32k3a(3)), name)(*params, size=n)
        res = dpnp.asnumpy(res).astype(numpy.float64)
        assert abs(res.mean() - mean) <= 5 * numpy.sqrt(var / n)
        assert abs(res.var() - var) <= 5 * var * numpy.sqrt(10 / n)


@pytest.mark.parametrize("bitgen", [PCG64DXSM, MRG32k3a])
class TestBitGeneratorState:
    def test_lock_is_reentrant(self, bitgen):
        bg = bitgen(1)

        def _use_state():
            with bg.lock:
                bg.state = bg.state

        t = threading.Thread(target=_use_state, daemon=True)
        t.start()
        t.join(timeout=10)
        assert not t.is_alive()

    @pytest.mark.parametrize("output", [True, False])
    @pytest.mark.parametrize("size", [-8, (2, -8), 2.0])
    def test_random_raw_bad_size(self, bitgen, size, output):
        bg = bitgen(1)
        bg.random_raw(9)
        state = bg.state
        assert_raises((TypeError, ValueError), bg.random_raw, size, output)
        assert bg.state == state


class TestDefaultRng:
    def test_reproducible(self):
        a = default_rng(123).random(100)
        b = default_rng(123).random(100)
        c = default_rng(124).random(100)
        assert_array_equal(a, b)
        assert not (a == c).all()

    def test_passthrough(self):
        rng = default_rng(0)
        assert default_rng(rng) is rng

        bg = Philox4x3210(0)
        assert default_rng(bg).bit_generator is bg

    def test_stream_advances(self):
        rng = default_rng(0)
        a = rng.random(10)
        b = rng.random(10)
        assert not (a == b).any()

    def test_spawn(self):
        rng = default_rng(0)
        children = rng.spawn(2)
        a, b = (c.random(10) for c in children)
        assert isinstance(children[0], Generator)
        assert not (a == b).any()

    def test_bad_bit_generator(self):
        assert_raises(TypeError, Generator, numpy.random.PCG64(0))

        rng = default_rng(0)
        assert_raises_regex(
            TypeError,
            "must be an instance of dpnp.random.BitGenerator",
            setattr,
            rng,
            "bit_generator",
            5,
        )
        bg = Philox4x3210(1)
        rng.bit_generator = bg
        assert rng.bit_generator is bg

    def test_repr_and_device(self):
        rng = default_rng(0)
        assert str(rng) == "Generator(Philox4x3210)"
        assert repr(rng) == f"Generator(Philox4x3210) at 0x{id(rng):X}"
        assert rng.sycl_device == rng.bit_generator.sycl_device
        assert rng.sycl_queue == rng.bit_generator.sycl_queue


class TestFloatMethods:
    # method name, positional parameters
    cases = [
        ("random", ()),
        ("uniform", (-1.0, 2.0)),
        ("standard_normal", ()),
        ("normal", (1.0, 2.0)),
        ("lognormal", (0.0, 0.5)),
        ("standard_exponential", ()),
        ("exponential", (2.0,)),
        ("standard_gamma", (0.5,)),
        ("gamma", (3.0, 2.0)),
        ("chisquare", (3.0,)),
        ("beta", (0.5, 2.0)),
        ("standard_cauchy", ()),
        ("wald", (1.0, 2.0)),
        ("pareto", (3.0,)),
        ("weibull", (2.0,)),
        ("power", (3.0,)),
        ("rayleigh", (2.0,)),
        ("laplace", (1.0, 2.0)),
        ("gumbel", (1.0, 2.0)),
        ("logistic", (1.0, 2.0)),
        ("triangular", (0.0, 1.0, 3.0)),
        ("vonmises", (0.5, 2.0)),
        ("noncentral_chisquare", (3.0, 2.0)),
        ("standard_t", (5.0,)),
        ("f", (5.0, 7.0)),
        ("noncentral_f", (5.0, 7.0, 2.0)),
    ]

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("name, params", cases)
    def test_shape_dtype(self, name, params, dtype):
        rng = default_rng(0)
        meth = getattr(rng, name)

        res = meth(*params, size=(3, 4), dtype=dtype)
        assert isinstance(res, dpnp.ndarray)
        assert res.shape == (3, 4)
        assert res.dtype == dtype
        assert dpnp.isfinite(res).all()

        res = meth(*params, dtype=dtype)
        assert res.shape == ()

        res = meth(*params, size=0, dtype=dtype)
        assert res.shape == (0,)

    @pytest.mark.parametrize("name, params", cases)
    def test_default_dtype(self, name, params):
        rng = default_rng(0)
        res = getattr(rng, name)(*params, size=2)
        assert res.dtype == dpnp.default_float_type(sycl_queue=rng.sycl_queue)

    @pytest.mark.parametrize("name, params", cases)
    def test_bad_dtype(self, name, params):
        rng = default_rng(0)
        meth = getattr(rng, name)
        assert_raises(TypeError, meth, *params, size=2, dtype=numpy.int32)

    @pytest.mark.parametrize("usm_type", ["device", "shared", "host"])
    def test_usm_type(self, usm_type):
        res = default_rng(0).normal(size=4, usm_type=usm_type)
        assert res.usm_type == usm_type

    @pytest.mark.parametrize("dtype", float_dtypes)
    def test_random_range(self, dtype):
        res = dpnp.asnumpy(default_rng(1).random(10**6, dtype=dtype))
        assert res.min() >= 0
        assert res.max() < 1

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize(
        "name, params, mean, var",
        [
            ("random", (), 0.5, 1 / 12),
            ("uniform", (-1.0, 3.0), 1.0, 16 / 12),
            ("standard_normal", (), 0.0, 1.0),
            ("normal", (1.0, 2.0), 1.0, 4.0),
            (
                "lognormal",
                (0.0, 0.5),
                numpy.exp(0.125),
                (numpy.exp(0.25) - 1) * numpy.exp(0.25),
            ),
            ("standard_exponential", (), 1.0, 1.0),
            ("exponential", (2.0,), 2.0, 4.0),
            ("standard_gamma", (0.5,), 0.5, 0.5),
            ("standard_gamma", (1.0,), 1.0, 1.0),
            ("gamma", (3.0, 2.0), 6.0, 12.0),
            ("chisquare", (3.0,), 3.0, 6.0),
            ("beta", (0.5, 2.0), 0.2, 8.0 / 175),
            ("beta", (0.5, 0.5), 0.5, 0.125),
            ("beta", (2.0, 3.0), 0.4, 0.04),
            ("wald", (1.0, 2.0), 1.0, 0.5),
            ("wald", (3.0, 50.0), 3.0, 27 / 50),
            ("pareto", (20.0,), 1 / 19, 20 / (19**2 * 18)),
            (
                "weibull",
                (2.0,),
                math.gamma(1.5),
                math.gamma(2.0) - math.gamma(1.5) ** 2,
            ),
            ("weibull", (0.0,), 0.0, 0.0),
            ("power", (3.0,), 0.75, 0.0375),
            ("rayleigh", (2.0,), 2 * math.sqrt(math.pi / 2), 2 * (4 - math.pi)),
            ("laplace", (1.0, 2.0), 1.0, 8.0),
            (
                "gumbel",
                (1.0, 2.0),
                1 + 2 * 0.5772156649015329,
                math.pi**2 * 4 / 6,
            ),
            ("logistic", (1.0, 2.0), 1.0, math.pi**2 * 4 / 3),
            ("triangular", (0.0, 1.0, 3.0), 4 / 3, 7 / 18),
            ("triangular", (0.0, 0.0, 1.0), 1 / 3, 1 / 18),
            # uniform on the circle, whatever mu is, as in NumPy
            ("vonmises", (0.5, 0.0), 0.0, math.pi**2 / 3),
            ("noncentral_chisquare", (3.0, 2.0), 5.0, 14.0),
            ("noncentral_chisquare", (0.5, 1.0), 1.5, 5.0),
            ("noncentral_chisquare", (3.0, 0.0), 3.0, 6.0),
            ("standard_t", (10.0,), 0.0, 1.25),
            ("f", (10.0, 30.0), 30 / 28, 2 * 900 * 38 / (10 * 28**2 * 26)),
            (
                "noncentral_f",
                (10.0, 30.0, 2.0),
                30 * 12 / (10 * 28),
                2 * 9 * (144 + 14 * 28) / (28**2 * 26),
            ),
        ],
    )
    def test_moments(self, name, params, mean, var, dtype):
        n = 10**6
        res = getattr(default_rng(2), name)(*params, size=n, dtype=dtype)
        res = dpnp.asnumpy(res).astype(numpy.float64)

        # five standard errors of the mean and of the variance, taking a
        # generous bound on the fourth central moment
        assert abs(res.mean() - mean) <= 5 * numpy.sqrt(var / n)
        assert abs(res.var() - var) <= 5 * var * numpy.sqrt(10 / n)

    @pytest.mark.parametrize("dtype", float_dtypes)
    def test_standard_cauchy(self, dtype):
        res = default_rng(2).standard_cauchy(size=10**6, dtype=dtype)
        q1, q2, q3 = numpy.quantile(dpnp.asnumpy(res), [0.25, 0.5, 0.75])
        assert abs(q1 + 1) < 0.01 and abs(q2) < 0.01 and abs(q3 - 1) < 0.01

    def test_standard_cauchy_float32_pair(self):
        # the first word rounds to 2**32 in float32, which made both normal
        # values of the pair 0, and the ratio 0 / 0
        bitgen = Philox4x3210(key=0, counter=50893511 << 64)
        res = Generator(bitgen).standard_cauchy(2, dtype=dpnp.float32)
        assert dpnp.isfinite(res).all()
        bitgen = Philox4x3210(key=0, counter=50893511 << 64)
        res = Generator(bitgen).standard_normal(2, dtype=dpnp.float32)
        assert (res != 0).all()

    @pytest.mark.parametrize("dtype", float_dtypes)
    def test_wald_limits(self, dtype):
        rng = default_rng(0)
        # the limit of the distribution, as NumPy gives
        res = rng.wald(1.0, numpy.inf, size=100, dtype=dtype)
        assert (dpnp.asnumpy(res) == 1).all()
        # 4 * scale overflowed to inf / inf
        res = rng.wald(1.0, 3e38, size=10**4, dtype=dtype)
        assert dpnp.isfinite(res).all()
        # NumPy's form cancels to 0 here in about half of the draws
        res = rng.wald(1e8, 1e-8, size=10**5, dtype=dtype)
        assert (dpnp.asnumpy(res) > 0).all()

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("frac", [0.3, 0.9])
    def test_wald_large_mean(self, frac, dtype):
        # mean * n**2 overflowed to a spurious 0, and mean + X to the wrong
        # branch; wald(c * m, c * s) is c times wald(m, s)
        c = frac * float(numpy.finfo(dtype).max)
        n = 10**5
        res = default_rng(0).wald(c, c, size=n, dtype=dtype)
        res = dpnp.asnumpy(res).astype(numpy.float64) / c
        ref = dpnp.asnumpy(default_rng(1).wald(1.0, 1.0, size=n))
        assert (res > 0).all()
        # samples above 1 / frac overflow to inf, as they should
        for q in (0.1, 0.3, 0.6):
            expected = numpy.quantile(ref, q)
            assert abs(numpy.quantile(res, q) - expected) < 0.03 * expected

    @pytest.mark.parametrize("dtype", float_dtypes)
    def test_wald_inf_mean(self, dtype):
        # NaN, as NumPy, rather than the limit scale / n**2
        res = default_rng(0).wald(numpy.inf, 1.0, size=100, dtype=dtype)
        assert dpnp.isnan(res).all()

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("dfnum, dfden", [(2e19, 2e19), (3e38, 3e38)])
    def test_f_large_df(self, dfnum, dfden, dtype):
        # the products of a chi-square and the other degrees of freedom
        # overflowed to inf / inf in single precision
        res = default_rng(0).f(dfnum, dfden, size=10**4, dtype=dtype)
        res = dpnp.asnumpy(res)
        assert numpy.isfinite(res).all()
        assert abs(numpy.median(res) - 1) < 0.01

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("dfnum, dfden", [(2e19, 2e19), (3e38, 3e38)])
    def test_noncentral_f_large_df(self, dfnum, dfden, dtype):
        # as for f, the products with the other degrees of freedom overflowed
        res = default_rng(0).noncentral_f(
            dfnum, dfden, 1.0, size=10**4, dtype=dtype
        )
        res = dpnp.asnumpy(res)
        assert numpy.isfinite(res).all()
        assert abs(numpy.median(res) - 1) < 0.01

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("df", [0.5, 1.0])
    def test_noncentral_large_nonc(self, df, dtype):
        # past the int64 Poisson draws of the mixture, which gave NaN
        nonc = 2e19
        rng = default_rng(0)
        res = rng.noncentral_chisquare(df, nonc, size=10**4, dtype=dtype)
        res = dpnp.asnumpy(res).astype(numpy.float64)
        assert numpy.isfinite(res).all()
        assert abs(res.mean() / nonc - 1) < 1e-6

        res = rng.noncentral_f(df, 1e30, nonc, size=10**4, dtype=dtype)
        res = dpnp.asnumpy(res).astype(numpy.float64)
        assert numpy.isfinite(res).all()
        assert abs(res.mean() * df / nonc - 1) < 1e-6

        res = rng.noncentral_chisquare(numpy.nan, nonc, size=100, dtype=dtype)
        assert dpnp.isnan(res).all()

    def test_noncentral_large_nonc_float32(self):
        # normal + sqrt(nonc) rounded the normal to the ulp of sqrt(nonc),
        # which left out every other float32 value
        nonc, n = 1e12, 10**5
        res = default_rng(0).noncentral_chisquare(
            3.0, nonc, size=n, dtype=dpnp.float32
        )
        res = dpnp.asnumpy(res)
        assert numpy.unique(res).size > 180
        res = res.astype(numpy.float64)
        sd = 2 * math.sqrt(nonc)
        assert abs(res.mean() - nonc) <= 5 * sd / math.sqrt(n)
        assert abs(res.std() / sd - 1) <= 5 / math.sqrt(2 * n)

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("df", [0.5, 1.0, 3.0])
    def test_noncentral_inf_nonc(self, df, dtype):
        # the limit, as NumPy gives for df above 1
        rng = default_rng(0)
        res = rng.noncentral_chisquare(df, numpy.inf, size=100, dtype=dtype)
        assert (dpnp.asnumpy(res) == numpy.inf).all()
        res = rng.noncentral_f(df, 5.0, numpy.inf, size=100, dtype=dtype)
        assert (dpnp.asnumpy(res) == numpy.inf).all()

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    @pytest.mark.parametrize("df", [0.5, 1.0])
    @pytest.mark.parametrize("which", ["below", "above", "below_2p64"])
    def test_noncentral_nonc_cutoff(self, df, which):
        # the mixture draws below twice NumPy's largest Poisson lam, and the
        # shortcut from there; with the mixture up to 2**64, the int64
        # Poisson draws cut off half of the spread
        nonc_max = 2.0**64 - 20 * math.sqrt(2.0**63)
        nonc = {
            "below": numpy.nextafter(nonc_max, 0),
            "above": numpy.nextafter(nonc_max, numpy.inf),
            "below_2p64": numpy.nextafter(2.0**64, 0),
        }[which]
        n = 10**5
        res = default_rng(10).noncentral_chisquare(df, nonc, size=n)
        res = dpnp.asnumpy(res)
        sd = 2 * math.sqrt(nonc)
        assert abs(res.std() / sd - 1) <= 0.05
        assert abs(res.mean() - nonc) <= 5 * sd / math.sqrt(n)

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("df", [0.5, 1.0])
    @pytest.mark.parametrize("nonc", [30.0, 1e6])
    def test_noncentral_mixture_ptrs(self, nonc, df, dtype):
        # a Poisson mixture for df <= 1, through PTRS for nonc / 2 >= 10
        n = 10**5
        res = default_rng(11).noncentral_chisquare(
            df, nonc, size=n, dtype=dtype
        )
        res = dpnp.asnumpy(res).astype(numpy.float64)
        mean, var = df + nonc, 2 * (df + 2 * nonc)
        assert abs(res.mean() - mean) <= 5 * math.sqrt(var / n)
        assert abs(res.var() - var) <= 6 * var * math.sqrt(2 / n)

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("kappa", [1e-9, 1e-6, 0.5, 2.0, 50.0, 1e7])
    def test_vonmises(self, kappa, dtype):
        n = 10**6
        mu = 3.0
        res = default_rng(2).vonmises(mu, kappa, size=n, dtype=dtype)
        res = dpnp.asnumpy(res).astype(numpy.float64)
        assert ((res >= -numpy.pi) & (res <= numpy.pi)).all()

        # E[cos(x - mu)] is I1(kappa) / I0(kappa)
        t = numpy.linspace(0, numpy.pi, 20001)
        w = numpy.exp(kappa * (numpy.cos(t) - 1))
        # trapezoid is new in NumPy 2.0
        trapz = numpy.trapz if numpy_version() < "2.0.0" else numpy.trapezoid
        expected = trapz(numpy.cos(t) * w, t) / trapz(w, t)
        assert abs(numpy.cos(res - mu).mean() - expected) < 5 / numpy.sqrt(n)
        # the angles are symmetric around mu
        assert abs(numpy.sin(res - mu).mean()) < 5 / numpy.sqrt(n)

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("kappa", [1e4, 1e6])
    def test_vonmises_large_kappa(self, kappa, dtype):
        # 1 - W and the angle lost most bits in single precision, which put
        # a fifth of the samples exactly on mu
        n = 10**5
        res = default_rng(3).vonmises(0.0, kappa, size=n, dtype=dtype)
        res = dpnp.asnumpy(res).astype(numpy.float64)
        assert (res == 0).mean() < 1e-4
        assert numpy.unique(numpy.abs(res)).size > 0.9 * n
        # the variance of the angle is about 1 / kappa
        assert abs(res.var() * kappa - 1) < 0.05

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("mu", [100.0, -100.0])
    def test_vonmises_large_kappa_large_mu(self, mu, dtype):
        # NumPy wraps the wrapped normal by one turn, leaving it near mu
        res = default_rng(0).vonmises(mu, 1e7, size=10**4, dtype=dtype)
        res = dpnp.asnumpy(res).astype(numpy.float64)
        assert ((res >= -numpy.pi) & (res <= numpy.pi)).all()
        assert numpy.abs(numpy.sin(res - mu)).max() < 0.01

    @pytest.mark.parametrize("dtype", float_dtypes)
    def test_vonmises_large_kappa_one_turn(self, dtype):
        # the fmod wrap rounded angles just past pi to every other value
        # near -pi; NumPy's one turn is exact
        res = default_rng(0).vonmises(3.14159, 1e7, size=10**4, dtype=dtype)
        res = dpnp.asnumpy(res)
        pi = numpy.array(numpy.pi, dtype=dtype)
        steps = (res[res < 0] + pi) / numpy.spacing(pi)
        assert steps.size > 1000
        assert (steps % 2 == 1).any()

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("mu", [numpy.inf, -numpy.inf])
    def test_vonmises_large_kappa_inf_mu(self, mu, dtype):
        # as NumPy's one turn, where the fmod wrap gives NaN
        res = default_rng(0).vonmises(mu, 1e7, size=100, dtype=dtype)
        assert (dpnp.asnumpy(res) == mu).all()

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("scale", [1e20, 1e-25])
    def test_triangular_scale(self, scale, dtype):
        # mode * right overflowed to inf, and underflowed to the endpoints
        n = 10**5
        res = default_rng(0).triangular(
            0.0, scale, 2 * scale, size=n, dtype=dtype
        )
        res = dpnp.asnumpy(res).astype(numpy.float64) / scale
        assert ((res > 0) & (res < 2)).all()
        # triangular(0, 1, 2) has mean 1 and variance 1 / 6
        assert abs(res.mean() - 1) < 5 * numpy.sqrt(1 / 6 / n)
        assert abs(res.var() - 1 / 6) < 0.01

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize(
        "left, mode, right",
        [
            (-numpy.inf, 0.0, 1.0),
            (-numpy.inf, -numpy.inf, 1.0),
            (0.0, 1.0, numpy.inf),
            (-numpy.inf, 0.0, numpy.inf),
        ],
    )
    def test_triangular_inf(self, left, mode, right, dtype):
        # NumPy's products give -inf for an infinite left, where scaling by
        # right - left gave NaN
        res = default_rng(0).triangular(left, mode, right, 100, dtype=dtype)
        expected = numpy.random.default_rng(0).triangular(
            left, mode, right, 100
        )
        assert_array_equal(dpnp.asnumpy(res), expected.astype(dtype))

    @pytest.mark.parametrize("dtype", float_dtypes)
    def test_triangular_range_overflow(self, dtype):
        # right - left overflows in dtype: NaN, as the Limitations say
        big = 0.6 * float(numpy.finfo(dtype).max)
        res = default_rng(0).triangular(-big, 0.0, big, size=100, dtype=dtype)
        assert dpnp.isnan(res).all()

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize(
        "name, params, lo, hi",
        [
            ("pareto", (1e-3,), 0, numpy.inf),
            ("weibull", (1e-3,), 0, numpy.inf),
            ("power", (1e-3,), 0, 1),
            ("power", (1e3,), 0, 1),
            ("wald", (1e10, 1e-10), 0, numpy.inf),
            ("wald", (1e-10, 1e10), 0, numpy.inf),
            ("triangular", (0.0, 1.0, 1.0), 0, 1),
            ("vonmises", (-3.0, 1e-3), -numpy.pi, numpy.pi),
            ("noncentral_chisquare", (1e-3, 1e-3), 0, numpy.inf),
            ("noncentral_f", (1e-3, 1e-3, 1e3), 0, numpy.inf),
        ],
    )
    def test_extreme_range(self, name, params, lo, hi, dtype):
        res = getattr(default_rng(1), name)(*params, size=10**5, dtype=dtype)
        res = dpnp.asnumpy(res)
        assert ((res >= lo) & (res <= hi)).all()

    @pytest.mark.parametrize(
        "name, params",
        [
            ("wald", (1.0, 1.0)),
            ("pareto", (1.0,)),
            ("weibull", (1.0,)),
            ("power", (1.0,)),
            ("rayleigh", (1.0,)),
            ("laplace", (0.0, 1.0)),
            ("gumbel", (0.0, 1.0)),
            ("logistic", (0.0, 1.0)),
            ("vonmises", (0.0, 1.0)),
            ("chisquare", (1.0,)),
            ("noncentral_chisquare", (1.0, 1.0)),
            ("standard_t", (1.0,)),
            ("f", (1.0, 1.0)),
            ("noncentral_f", (1.0, 1.0, 1.0)),
            ("gamma", (1.0, 1.0)),
            ("beta", (1.0, 1.0)),
        ],
    )
    def test_nan_param(self, name, params):
        # NaN passes NumPy's checks and gives NaN; every parameter is tried
        rng = default_rng(0)
        for i in range(len(params)):
            args = list(params)
            args[i] = numpy.nan
            res = dpnp.asnumpy(getattr(rng, name)(*args, size=100))
            assert numpy.isnan(res).all()

    @pytest.mark.parametrize("dtype", float_dtypes)
    def test_edge_branches(self, dtype):
        rng = default_rng(0)
        res = rng.standard_gamma(0.0, size=100, dtype=dtype)
        assert (dpnp.asnumpy(res) == 0).all()
        a = dpnp.asarray([0.0, -1.0], dtype=dtype)
        assert dpnp.isnan(rng.beta(a, 1.0, size=(8, 2), dtype=dtype)).all()
        res = rng.vonmises(0.0, numpy.nan, size=100, dtype=dtype)
        assert dpnp.isnan(res).all()
        for mu in (numpy.pi - 1e-4, -numpy.pi + 1e-4):
            res = rng.vonmises(mu, 1e7, size=10**4, dtype=dtype)
            assert (numpy.abs(dpnp.asnumpy(res)) <= numpy.pi).all()

    @pytest.mark.parametrize("size", [1000, 10**4 + 3])
    @pytest.mark.parametrize("dtype", float_dtypes)
    def test_gamma_one_is_exponential(self, size, dtype):
        # on CPU devices float64 gamma launches in work-groups of one and
        # exponential doesn't; the elements must draw the same words either way
        res = default_rng(0).standard_gamma(1.0, size=size, dtype=dtype)
        exp = default_rng(0).standard_exponential(size=size, dtype=dtype)
        rtol = 8 * numpy.finfo(dtype).eps
        assert_allclose(dpnp.asnumpy(res), dpnp.asnumpy(exp), rtol=rtol)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_beta_tiny_float64(self):
        # the shortcut for tiny a and b in double precision
        res = default_rng(0).beta(
            1e-110, 1e-110, size=10**5, dtype=dpnp.float64
        )
        res = dpnp.asnumpy(res)
        assert numpy.isin(res, (0.0, 1.0)).all()
        assert abs(res.mean() - 0.5) < 0.01

    # Cheng's algorithms BC and BB
    @pytest.mark.parametrize("a, b", [(2.0, 0.5), (1000.0, 1.1)])
    def test_beta_next_to_one_float32(self, a, b):
        # the rounding of the sum of the ratio skipped every other float
        x = default_rng(0).beta(a, b, size=2 * 10**6, dtype=dpnp.float32)
        x = dpnp.asnumpy(x).astype(numpy.float64)
        k = numpy.round((1 - x[x > 1 - 2.0**-20]) * 2**24).astype(numpy.int64)
        assert (numpy.bincount(k, minlength=7)[1:7] > 0).all()

    def test_beta_bc_tail_float32(self):
        # P(x < 1e-8) is 1e-9, but the rounding of the acceptance test of
        # algorithm BC let about 2e-6 of the samples there
        x = default_rng(0).beta(1.0000001, 0.1, size=10**7, dtype=dpnp.float32)
        assert (x < 1e-8).sum() <= 2

    def test_beta_gamma_ratio_next_to_one_float32(self):
        # 1 - x is close to an exponential of scale 2**-24, so x rounds to 1
        # for 1 - exp(-1/2) of the samples, and was 1 for over half of them
        x = default_rng(0).beta(2.0**24, 1, size=10**6, dtype=dpnp.float32)
        assert abs(float((x == 1).mean()) - 0.39347) < 0.005

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize(
        "a, b", [(numpy.inf, 2.0), (2.0, numpy.inf), (numpy.inf, numpy.inf)]
    )
    def test_beta_infinite_param(self, a, b, dtype):
        res = default_rng(0).beta(a, b, size=5, dtype=dtype)
        expected = numpy.random.default_rng(0).beta(a, b, size=5)
        assert_array_equal(res, expected.astype(dtype))

    @pytest.mark.parametrize("dtype", float_dtypes)
    def test_beta_large(self, dtype):
        # the sum of the two gamma draws overflowed, giving 0
        a = 0.6 * float(numpy.finfo(dtype).max)
        res = default_rng(0).beta(a, a, size=10**4, dtype=dtype)
        assert (abs(dpnp.asnumpy(res) - 0.5) < 1e-3).all()

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize(
        "a, b", [(1e-3, 1e-3), (0.01, 0.01), (0.3, 1e-4), (50.0, 0.01)]
    )
    def test_beta_range(self, a, b, dtype):
        # the samples underflow, which devices flushing subnormals to zero
        # and with inexact division once turned into inf or 1 + ulp
        res = dpnp.asnumpy(default_rng(1).beta(a, b, size=10**5, dtype=dtype))
        assert ((res >= 0) & (res <= 1)).all()

    @pytest.mark.parametrize(
        "a, b, mean",
        [
            (1e-30, 1e-30, 0.5),
            (1e-30, 3e-30, 0.25),
            # below the normal range of float32, so raised to its smallest
            (1e-40, 1e-40, 0.5),
            (1e-50, 1e-50, 0.5),
            (1e-50, 0.5, 0.0),
        ],
    )
    def test_beta_tiny_float32(self, a, b, mean):
        # in single precision the shortcut for tiny a and b never ran, and
        # the logarithms that ran instead gave NaN
        res = default_rng(0).beta(a, b, size=10**5, dtype=dpnp.float32)
        res = dpnp.asnumpy(res).astype(numpy.float64)
        assert not numpy.isnan(res).any()
        assert abs(res.mean() - mean) < 0.01

    @pytest.mark.parametrize(
        "name, params",
        [
            ("f", (1e-300, 7.0)),
            ("f", (5.0, 1e-300)),
            ("f", (5.0, 1e-45)),
            ("noncentral_f", (5.0, 1e-300, 1.0)),
            ("noncentral_f", (5.0, 1e-45, 1.0)),
            ("noncentral_f", (1e-300, 5.0, 1.0)),
            ("noncentral_f", (1e-45, 5.0, 1.0)),
            ("standard_t", (1e-300,)),
            ("standard_t", (1e-45,)),
            ("wald", (1e-300, 1.0)),
            ("wald", (1e-300, 1e-300)),
            # not Python scalars, so not on the fast path
            ("wald", (numpy.float64(1e-300), [1e-300])),
        ],
    )
    def test_tiny_params_float32(self, name, params):
        # host parameters that are 0 in float32 gave NaN, as for beta
        rng = default_rng(0)
        res = getattr(rng, name)(*params, size=10**4, dtype=dpnp.float32)
        assert not dpnp.isnan(res).any()

    def test_beta_tiny_and_zero_uniform_float32(self):
        # the first words give U = 0.0015 and V = 0, so log(U) / a is -inf
        # for the tiny a, and so is log(V) / b
        bitgen = Philox4x3210(key=0, counter=1202041481)
        u = Generator(bitgen).random(2, dtype=dpnp.float32)
        assert 0 < u[0] < 0.01 and u[1] == 0
        bitgen = Philox4x3210(key=0, counter=1202041481)
        res = Generator(bitgen).beta(1e-40, 0.5, size=1, dtype=dpnp.float32)
        assert dpnp.asnumpy(res)[0] == 1

    def test_beta_tiny_and_zero_uniform_u_float32(self):
        # the first words give U = 0 and V = 0.011, so log(V) / b is -inf
        # for the tiny b, and so is log(U) / a
        bitgen = Philox4x3210(key=0, counter=1268626110 << 64)
        u = Generator(bitgen).random(2, dtype=dpnp.float32)
        assert u[0] == 0 and 0 < u[1] < 0.015
        bitgen = Philox4x3210(key=0, counter=1268626110 << 64)
        res = Generator(bitgen).beta(0.5, 1e-40, size=1, dtype=dpnp.float32)
        assert dpnp.asnumpy(res)[0] == 0

    def test_array_params(self):
        rng = default_rng(3)
        loc = dpnp.arange(4.0)[:, None] * 10
        res = rng.normal(loc, 1.0, size=(4, 10000))
        assert res.shape == (4, 10000)
        assert_allclose(res.mean(axis=1), [0.0, 10.0, 20.0, 30.0], atol=0.1)

        # the output shape is the broadcast shape of the parameters
        res = rng.gamma(dpnp.ones(3), numpy.ones((2, 1)))
        assert res.shape == (2, 3)

        # parameters given as lists
        res = rng.uniform([0.0, 10.0], [1.0, 11.0], size=(1000, 2))
        res = dpnp.asnumpy(res)
        assert (res[:, 0] < 1).all() and (res[:, 1] >= 10).all()

    def test_array_params_chisquare(self):
        df = dpnp.asarray([1.0, 10.0])
        res = default_rng(4).chisquare(df, size=(10**5, 2))
        assert_allclose(res.mean(axis=0), [1.0, 10.0], rtol=0.05)

    @pytest.mark.parametrize(
        "name, values",
        [
            ("exponential", (2.0,)),
            ("normal", (5.0, 0.5)),
            ("triangular", (0.0, 1.0, 3.0)),
        ],
    )
    def test_param_arrays_outlive_the_call(self, name, values):
        q = dpctl.SyclQueue()
        n = 2**16

        def params():
            return [
                dpnp.full(n, v, dtype="f4", usm_type="host", sycl_queue=q)
                for v in values
            ]

        kept = params()
        expected = getattr(default_rng(0, sycl_queue=q), name)(
            *kept, dtype="f4"
        )

        dropped = params()
        a = dpnp.ones((3072, 3072), dtype="f4", sycl_queue=q)
        dpu.SequentialOrderManager[q].wait()
        # the draw waits on the matmul, so parameters freed too early get
        # reallocated and overwritten from the host before the kernel reads them
        dpnp.matmul(a, a)
        res = getattr(default_rng(0, sycl_queue=q), name)(*dropped, dtype="f4")
        del dropped
        for _ in range(4):
            x = dpnp.empty(n, dtype="f4", usm_type="host", sycl_queue=q)
            mem = dpnp.get_usm_ndarray(x).usm_data
            numpy.frombuffer(mem, dtype="f4")[:] = 1e6
        assert_array_equal(res, expected)

    @pytest.mark.parametrize(
        "param_shape, expected",
        [
            ((), True),
            ((1, 1), True),
            ((2,), True),
            ((1, 3, 2), True),
            ((5, 3, 2), True),
            ((3, 1), False),
            ((5, 1, 2), False),
        ],
    )
    def test_repeats_along_samples(self, param_shape, expected):
        assert _repeats_along_samples(param_shape, (5, 3, 2)) is expected

    @pytest.mark.parametrize("param_shape", [(2,), (1, 1), (3, 2), (3, 1)])
    def test_broadcast_params(self, param_shape):
        # a parameter read cyclically gives the values of its full copy
        shape = (5, 3, 2)
        loc = dpnp.arange(math.prod(param_shape) * 1.0).reshape(param_shape)
        scale = loc + 1
        res = default_rng(7).normal(loc, scale, size=shape)
        full = [dpnp.broadcast_to(p, shape).copy() for p in (loc, scale)]
        assert_array_equal(res, default_rng(7).normal(*full, size=shape))

    @pytest.mark.parametrize("scale", [2.0, "full"])
    def test_one_broadcast_param(self, scale):
        # one repeating parameter makes the whole launch read cyclically
        shape = (5, 3, 2)
        loc = dpnp.arange(2.0)
        if scale == "full":
            scale = dpnp.arange(1.0, 31.0).reshape(shape)
        res = default_rng(7).normal(loc, scale, size=shape)
        full = dpnp.broadcast_to(loc, shape).copy()
        assert_array_equal(res, default_rng(7).normal(full, scale, size=shape))

    def test_array_scale(self):
        scale = dpnp.asarray([1.0, 10.0])
        res = default_rng(4).normal(0.0, scale, size=(10000, 2))
        assert_allclose(res.std(axis=0), [1.0, 10.0], rtol=0.05)

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    @pytest.mark.parametrize("method", ["normal", "uniform"])
    def test_python_float_params(self, method):
        # Python scalars skip the NumPy checks but keep their float64 value
        def draw(a, b):
            rng = default_rng(7)
            return getattr(rng, method)(a, b, 100, dtype=dpnp.float64)

        expected = draw(numpy.float64(0.1), numpy.float64(0.7))
        assert_array_equal(draw(0.1, 0.7), expected)

    @pytest.mark.parametrize(
        "size",
        [
            True,
            [True],
            numpy.bool_(True),
            numpy.array(True),
            -1,
            (2, -1),
            2.0,
            (2.0,),
            numpy.array([[2]]),
        ],
    )
    def test_bad_size(self, size):
        _assert_same_error(
            lambda: numpy.random.default_rng(0).normal(size=size),
            lambda: default_rng(0).normal(size=size),
        )

    @pytest.mark.parametrize(
        "size",
        [numpy.int64(3), numpy.array(3), dpnp.array(3), (numpy.int64(2), 3)],
    )
    def test_size_castable_to_integer(self, size):
        res = default_rng(0).normal(size=size)
        assert res.shape == numpy.random.default_rng(0).normal(size=size).shape

    def test_size_not_broadcastable(self):
        rng = default_rng(0)
        assert_raises_regex(
            ValueError,
            "not compatible with broadcast",
            rng.normal,
            numpy.zeros(3),
            1.0,
            size=(2,),
        )

    @pytest.mark.parametrize(
        "name, params, msg",
        [
            ("normal", (0.0, -1.0), "scale < 0"),
            ("lognormal", (0.0, -1.0), "sigma < 0"),
            ("exponential", (-1.0,), "scale < 0"),
            ("standard_gamma", (-1.0,), "shape < 0"),
            ("gamma", (1.0, -1.0), "scale < 0"),
            ("chisquare", (0.0,), "df <= 0"),
            ("beta", (0.0, 1.0), "a <= 0"),
            ("beta", (1.0, 0.0), "b <= 0"),
        ],
    )
    def test_scalar_checks(self, name, params, msg):
        rng = default_rng(0)
        assert_raises_regex(ValueError, msg, getattr(rng, name), *params)

    def test_uniform_overflow(self):
        rng = default_rng(0)
        big = numpy.finfo(numpy.float64).max
        assert_raises(OverflowError, rng.uniform, -big, big)

    def test_uniform_overflow_float32(self):
        # the kernel subtracts the bounds in the sampling type
        rng = default_rng(0)
        args = (-3e38, 3e38)
        assert_raises(OverflowError, rng.uniform, *args, dtype=dpnp.float32)
        assert_raises(
            OverflowError, rng.uniform, 0.0, [1e39], dtype=dpnp.float32
        )
        if has_support_aspect64():
            res = rng.uniform(*args, size=100, dtype=dpnp.float64)
            assert dpnp.isfinite(res).all()

    @pytest.mark.parametrize("dtype", float_dtypes)
    def test_uniform_tiny_range(self, dtype):
        # the product with the range must not be reassociated, or it rounds
        # through a denormal and goes above `high`
        high = 1.5 * numpy.finfo(dtype).tiny
        n = 4099
        u = dpnp.asnumpy(default_rng(7).random(n, dtype=dtype))
        res = dpnp.asnumpy(default_rng(7).uniform(0, high, n, dtype=dtype))
        expected = dtype(0) + (dtype(high) - dtype(0)) * u
        assert_array_equal(res, expected)
        assert res.max() < high

    @pytest.mark.parametrize("bad", [numpy.inf, -numpy.inf, numpy.nan])
    def test_uniform_device_and_host_bounds(self, bad):
        # a host bound is checked even when the other one is on the device
        rng = default_rng(0)
        low = dpnp.zeros(1)
        assert_raises_regex(
            OverflowError,
            "Range exceeds valid bounds",
            rng.uniform,
            low,
            numpy.array([bad]),
        )
        assert_raises(OverflowError, rng.uniform, bad, dpnp.ones(1))
        assert_raises(OverflowError, rng.uniform, low, 1e39, dtype=dpnp.float32)
        assert rng.uniform(low, 1.0).shape == (1,)

    @pytest.mark.parametrize("name", ["normal", "uniform"])
    def test_device_param_dtype(self, name):
        rng = default_rng(0)
        assert_raises_regex(
            TypeError,
            "Cannot cast array data",
            getattr(rng, name),
            dpnp.arange(3) * 1j,
        )
        res = getattr(rng, name)(dpnp.arange(3), dtype=dpnp.float32)
        assert res.dtype == dpnp.float32
        if has_support_aspect64():
            # float64 parameters feed a float32 draw
            res = getattr(rng, name)(
                dpnp.zeros(3, dtype=dpnp.float64), dtype=dpnp.float32
            )
            assert res.dtype == dpnp.float32

    @pytest.mark.parametrize(
        "usm_types, expected",
        [
            (["shared"], "shared"),
            (["host"], "host"),
            (["shared", "host"], "shared"),
            (["device", "host"], "device"),
        ],
    )
    def test_usm_type_follows_params(self, usm_types, expected):
        rng = default_rng(0)
        params = [dpnp.ones(2, usm_type=u) for u in usm_types]
        if len(params) == 1:
            params.append(1.0)
        assert rng.normal(*params).usm_type == expected
        assert rng.uniform(*params).usm_type == expected
        # an explicit usm_type wins
        assert rng.normal(*params, usm_type="device").usm_type == "device"
        # host parameters alone give a device array
        assert rng.normal([1.0, 2.0]).usm_type == "device"

    @pytest.mark.parametrize("method", ["zig", "inv", "x", None])
    def test_standard_exponential_method(self, method):
        # as in NumPy, method is not checked, and both draw by inversion
        rng = default_rng(0)
        res = rng.standard_exponential(3, method=method)
        assert_array_equal(res, default_rng(0).standard_exponential(3))

    def test_out_overlapping_param(self):
        # a parameter overlapping `out` is read before `out` is written
        dt = dpnp.default_float_type()
        x = dpnp.arange(1, 10, dtype=dt)
        expected = default_rng(3).standard_gamma(dpnp.copy(x[:-1]))
        out = x[1:]
        res = default_rng(3).standard_gamma(x[:-1], out=out)
        assert res is out
        assert_array_equal(out, expected)
        assert x[0] == 1

        # an exact alias needs no copy
        y = dpnp.arange(1, 9, dtype=dt)
        expected = default_rng(3).standard_gamma(dpnp.copy(y))
        default_rng(3).standard_gamma(y, out=y)
        assert_array_equal(y, expected)

        # a smaller parameter is read by many work-items, so it is copied
        z = dpnp.arange(1, 9, dtype=dt).reshape(4, 2)
        expected = default_rng(3).standard_gamma(dpnp.copy(z[0]), size=(4, 2))
        default_rng(3).standard_gamma(z[0], out=z)
        assert_array_equal(z, expected)

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize(
        "name, params",
        [
            ("random", ()),
            ("standard_normal", ()),
            ("standard_exponential", ()),
            ("standard_gamma", (2.0,)),
        ],
    )
    def test_out(self, name, params, dtype):
        out = dpnp.empty((3, 5), dtype=dtype)
        res = getattr(default_rng(5), name)(*params, dtype=dtype, out=out)
        assert res is out

        expected = getattr(default_rng(5), name)(
            *params, size=(3, 5), dtype=dtype
        )
        assert_array_equal(out, expected)

    def test_out_errors(self):
        rng = default_rng(0)
        out = dpnp.empty(3, dtype=dpnp.float32)
        assert_raises(TypeError, rng.random, out=numpy.empty(3))
        assert_raises(TypeError, rng.random, dtype=dpnp.int32, out=out)
        assert_raises(TypeError, rng.random, dtype=dpnp.float64, out=out)
        assert_raises(ValueError, rng.random, size=4, out=out, dtype=out.dtype)

        # the default dtype applies even when out is given
        default = dpnp.default_float_type(sycl_queue=rng.sycl_queue)
        other = dpnp.float32 if default == dpnp.float64 else None
        if other is not None:
            assert_raises(TypeError, rng.random, out=dpnp.empty(3, dtype=other))

        # out must be contiguous, as in NumPy, each with its default dtype
        np_big = numpy.empty((3, 10))
        big = dpnp.empty((3, 10), dtype=default)
        _assert_same_error(
            lambda: numpy.random.default_rng(0).random(out=np_big[:, ::2]),
            lambda: rng.random(out=big[:, ::2]),
        )
        _assert_same_error(
            lambda: numpy.random.default_rng(0).random(out=np_big[:, :3].T),
            lambda: rng.random(out=big[:, :3].T),
        )

    @pytest.mark.parametrize("name", ["random", "standard_normal"])
    def test_out_usm_ndarray(self, name):
        out = dpnp.get_usm_ndarray(dpnp.empty(6, dtype=dpnp.float32))
        res = getattr(default_rng(5), name)(dtype=dpnp.float32, out=out)
        assert res is out
        expected = getattr(default_rng(5), name)(6, dtype=dpnp.float32)
        assert_array_equal(out, expected)

    @pytest.mark.parametrize("name", ["random", "standard_normal"])
    def test_out_f_contiguous(self, name):
        # as in NumPy, an F-contiguous out is filled in memory order
        out = dpnp.empty((3, 4), dtype=dpnp.float32, order="F")
        res = getattr(default_rng(5), name)(dtype=dpnp.float32, out=out)
        assert res is out
        expected = getattr(default_rng(5), name)((4, 3), dtype=dpnp.float32)
        assert_array_equal(out, expected.T)

        usm_out = dpnp.get_usm_ndarray(dpnp.empty_like(out, order="F"))
        res = getattr(default_rng(5), name)(dtype=dpnp.float32, out=usm_out)
        assert res is usm_out
        assert_array_equal(usm_out, expected.T)

    def test_out_c_contiguous(self):
        # with array parameters, out must be C-contiguous, as in NumPy
        np_rng = numpy.random.default_rng(0)
        rng = default_rng(0)
        dt = dpnp.default_float_type(sycl_queue=rng.sycl_queue)
        for np_out, out in [
            (
                numpy.empty((3, 4), order="F"),
                dpnp.empty((3, 4), dtype=dt, order="F"),
            ),
            (numpy.empty((3, 8))[:, ::2], dpnp.empty((3, 8), dtype=dt)[:, ::2]),
        ]:
            _assert_same_error(
                lambda: np_rng.standard_gamma(2.0, out=np_out),
                lambda: rng.standard_gamma(2.0, out=out),
            )

    def test_out_read_only(self):
        out = dpnp.empty(3, dtype=dpnp.float32)
        out.flags.writable = False
        assert_raises_regex(
            ValueError,
            "must be contiguous, writable",
            default_rng(0).random,
            dtype=dpnp.float32,
            out=out,
        )

    def test_device_params_terminate(self):
        # the parameters on which the rejection samplers could loop forever
        # give NaN
        rng = default_rng(0)
        nan, inf = numpy.nan, numpy.inf

        res = rng.beta(dpnp.asarray([-inf, -1.0, 0.0, nan]), 1.0, size=(8, 4))
        assert dpnp.isnan(res).all()

        # a shape just below zero would reject nearly every draw
        shape = dpnp.asarray([-1e-8, -1e-12, -1e-30, -1.0])
        res = rng.standard_gamma(shape, size=(8, 4))
        assert dpnp.isnan(res).all()
        res = rng.chisquare(shape, size=(8, 4))
        assert dpnp.isnan(res).all()
        res = rng.standard_gamma(shape.astype(dpnp.float32), dtype="f4")
        assert dpnp.isnan(res).all()
        rng.standard_t(shape)

    @pytest.mark.parametrize("dtype", float_dtypes)
    def test_triangular_device_param(self, dtype):
        left = dpnp.asarray([0.0, 1.0], dtype=dtype)
        res = default_rng(0).triangular(
            left, 1.0, 3.0, size=(10**4, 2), dtype=dtype
        )
        assert ((res >= left) & (res <= 3.0)).all()
        mean = dpnp.asnumpy(res).astype(numpy.float64).mean(axis=0)
        assert_allclose(mean, [4 / 3, 5 / 3], atol=0.03)

    def test_beta_device_param_float32(self):
        # only host parameters are raised to float32 tiny
        a = dpnp.asarray([0.5, 2.0, 1e-30], dtype=dpnp.float32)
        res = default_rng(0).beta(a, 1.0, size=(10**4, 3), dtype=dpnp.float32)
        assert not dpnp.isnan(res).any()
        mean = dpnp.asnumpy(res).astype(numpy.float64).mean(axis=0)
        assert_allclose(mean, [1 / 3, 2 / 3, 0], atol=0.01)

    def test_host_params_terminate(self):
        # valid parameters on which rounding in single precision made every
        # draw of the rejection sampler fail
        rng = default_rng(0)
        kappa = [5e-5, 1e-4, 3e-4, 4e-4]
        res = rng.vonmises(0.0, kappa, size=(8, 4), dtype=dpnp.float32)
        assert (dpnp.abs(res) <= numpy.pi).all()


class TestIntegers:
    @pytest.mark.parametrize("dtype", integer_dtypes)
    def test_full_range(self, dtype):
        if dtype == numpy.bool_:
            lo, hi = 0, 1
        else:
            info = numpy.iinfo(dtype)
            lo, hi = int(info.min), int(info.max)

        rng = default_rng(6)
        res = rng.integers(lo, hi, size=10**5, dtype=dtype, endpoint=True)
        assert res.dtype == dtype
        res = dpnp.asnumpy(res)
        assert res.min() >= lo and res.max() <= hi

        if numpy.dtype(dtype).itemsize == 1:
            # every value of a small type is drawn
            assert len(numpy.unique(res)) == hi - lo + 1

        # an exclusive high may be one past the maximum
        res = rng.integers(lo, hi + 1, size=10, dtype=dtype)
        assert res.dtype == dtype

    @pytest.mark.parametrize("dtype", integer_dtypes[1:])
    def test_bounds(self, dtype):
        rng = default_rng(7)
        res = dpnp.asnumpy(rng.integers(3, 10, size=10**5, dtype=dtype))
        assert_equal(numpy.unique(res), numpy.arange(3, 10, dtype=dtype))

        res = dpnp.asnumpy(
            rng.integers(3, 10, size=10**5, dtype=dtype, endpoint=True)
        )
        assert_equal(numpy.unique(res), numpy.arange(3, 11, dtype=dtype))

        res = dpnp.asnumpy(rng.integers(5, size=1000, dtype=dtype))
        assert_equal(numpy.unique(res), numpy.arange(5, dtype=dtype))

        # a single-value range
        res = dpnp.asnumpy(rng.integers(4, 5, size=10, dtype=dtype))
        assert (res == 4).all()

    def test_uniformity(self):
        # a range that is not a power of two is not biased
        n, k = 10**6, 3
        res = dpnp.asnumpy(default_rng(8).integers(0, k, size=n))
        counts = numpy.bincount(res, minlength=k)
        assert (abs(counts - n / k) < 5 * numpy.sqrt(n / k)).all()

    def test_large_range(self):
        rng = default_rng(9)
        hi = (1 << 64) - 12345
        res = dpnp.asnumpy(rng.integers(0, hi, size=10**4, dtype=numpy.uint64))
        assert (res < hi).all()
        # about half of the values are at least 2**63
        assert 0.4 < (res >= (1 << 63)).mean() < 0.6

    @pytest.mark.parametrize(
        "dtype, high", [(numpy.uint32, 3 * 2**30), (numpy.uint64, 3 * 2**62)]
    )
    def test_lemire_rejection(self, dtype, high):
        # a quarter of the first draws is rejected; without the rejection,
        # the residues mod 3 are 1/2, 1/4, 1/4
        n = 10**6
        x = default_rng(11).integers(0, high, size=n, dtype=dtype)
        x = dpnp.asnumpy(x)
        assert x.max() < high
        freq = numpy.bincount((x % 3).astype(numpy.int64), minlength=3) / n
        assert (abs(freq - 1 / 3) <= 5 * math.sqrt(2 / 9 / n)).all()
        top = (x >= dtype(high // 2)).mean()
        assert abs(top - 0.5) <= 5 * math.sqrt(0.25 / n)

    @pytest.mark.parametrize("high", [10**13, 2**40 + 12345])
    def test_umul_hi(self, high):
        # a 64-bit Lemire draw is (raw * high) >> 64 for the raw word of the
        # same stream, but where a rare rejection shifts the stream
        n, dtype = 10**5, numpy.uint64
        raw = default_rng(21).integers(
            0, 2**64 - 1, size=n, endpoint=True, dtype=dtype
        )
        res = default_rng(21).integers(0, high, size=n, dtype=dtype)
        expected = numpy.array(
            [(int(r) * high) >> 64 for r in dpnp.asnumpy(raw)], dtype=dtype
        )
        assert (dpnp.asnumpy(res) != expected).mean() < 0.01

    @pytest.mark.parametrize(
        "dtype",
        [numpy.int8, numpy.uint16, numpy.int32, numpy.int64, numpy.uint64],
    )
    def test_low_eq_high_endpoint(self, dtype):
        rng = default_rng(0)
        res = rng.integers(5, 5, size=100, dtype=dtype, endpoint=True)
        assert (dpnp.asnumpy(res) == 5).all()
        bound = numpy.array([3, 7])
        res = rng.integers(
            bound, bound, size=(10, 2), dtype=dtype, endpoint=True
        )
        assert (dpnp.asnumpy(res) == bound).all()

    def test_default_dtype(self):
        res = default_rng(0).integers(10, size=3)
        assert res.dtype == dpnp.int64

    def test_array_bounds(self):
        rng = default_rng(10)
        high = dpnp.asarray([1, 10, 100])
        res = rng.integers(0, high, size=(1000, 3))
        assert res.shape == (1000, 3)
        res = dpnp.asnumpy(res)
        assert (res < dpnp.asnumpy(high)).all()
        assert res[:, 0].max() == 0
        assert res[:, 2].max() > 50

        # an exclusive high of max + 1 does not overflow
        res = rng.integers(numpy.array([0, 250]), 256, dtype=numpy.uint8)
        assert res.dtype == numpy.uint8
        assert dpnp.asnumpy(res)[1] >= 250

        res = rng.integers(-1, [3, 2**63], size=(1000, 2))
        res = dpnp.asnumpy(res)
        assert res[:, 0].min() == -1 and res[:, 0].max() == 2
        assert (res[:, 1] >= -1).all() and (res[:, 1] > 2**62).any()

    def test_float_array_bounds(self):
        # truncated to integers, as in NumPy
        res = default_rng(0).integers([0.5, -0.5], 2.5, size=(1000, 2))
        assert_equal(numpy.unique(dpnp.asnumpy(res)), [0, 1])

    def test_float_array_bounds_uint64(self):
        # NumPy truncates the bounds of the 64-bit types before their checks
        low = numpy.array([-0.5])
        res = default_rng(0).integers(low, 5, size=1000, dtype=numpy.uint64)
        expected = numpy.random.default_rng(0).integers(
            low, 5, size=1000, dtype=numpy.uint64
        )
        assert_equal(numpy.unique(dpnp.asnumpy(res)), numpy.unique(expected))

    def test_mixed_sign_bounds(self):
        # compared exactly, where int64 with uint64 promotes to float64
        low = numpy.array([2**53], dtype=numpy.int64)
        high = numpy.array([2**53 + 1], dtype=numpy.uint64)
        res = default_rng(0).integers(low, high, size=10)
        assert (dpnp.asnumpy(res) == 2**53).all()
        assert_raises_regex(
            ValueError,
            "low > high",
            default_rng(0).integers,
            high,
            low,
            endpoint=True,
        )

    @pytest.mark.parametrize(
        "args, kwargs, msg",
        [
            ((5, 5), {}, "low >= high"),
            ((5, 4), {"endpoint": True}, "low > high"),
            # checked after the truncation, as in NumPy
            (([1.1], [1.9]), {}, "low >= high"),
            (([1.1], 1.9), {}, "low >= high"),
            ((-1, 5), {"dtype": numpy.uint8}, "low is out of bounds for uint8"),
            (
                (0, 257),
                {"dtype": numpy.uint8},
                "high is out of bounds for uint8",
            ),
            ((0, 256), {"dtype": numpy.uint8, "endpoint": True}, "high is out"),
            ((0, 3), {"dtype": numpy.bool_}, "high is out of bounds for bool"),
            # an empty broadcast without `size` still checks the bounds
            (
                (-1, numpy.empty(0, dtype=numpy.int64)),
                {"dtype": numpy.uint8},
                "low is out of bounds for uint8",
            ),
            (
                (numpy.empty(0, dtype=numpy.int64), 300),
                {"dtype": numpy.uint8},
                "high is out of bounds for uint8",
            ),
        ],
    )
    def test_errors(self, args, kwargs, msg):
        rng = default_rng(0)
        assert_raises_regex(ValueError, msg, rng.integers, *args, **kwargs)

    @pytest.mark.parametrize("dtype", [numpy.int8, numpy.uint8, numpy.int64])
    @pytest.mark.parametrize("as_list", [False, True])
    def test_host_bound_with_device_bound(self, dtype, as_list):
        # no device bound makes these host bounds valid
        rng = default_rng(0)
        info = numpy.iinfo(dtype)
        lo, hi = int(info.min), int(info.max)
        dev = dpnp.asarray([5], dtype=dtype)
        wrap = (lambda x: [x]) if as_list else (lambda x: x)
        for args, endpoint in [
            ((dev, wrap(lo)), False),
            ((dev, wrap(lo - 1)), True),
            ((wrap(hi + 1), dev), False),
            ((wrap(hi + 1), dev), True),
        ]:
            assert_raises(
                ValueError, rng.integers, *args, dtype=dtype, endpoint=endpoint
            )

        # the outermost valid ones
        res = rng.integers(dev, wrap(hi + 1), size=100, dtype=dtype)
        assert (dpnp.asnumpy(res) >= 5).all()
        res = rng.integers(wrap(lo), dev, size=100, dtype=dtype)
        assert (dpnp.asnumpy(res) < 5).all()

    def test_bad_dtype(self):
        rng = default_rng(0)
        assert_raises(TypeError, rng.integers, 0, 5, dtype=numpy.float32)

    @pytest.mark.parametrize("usm", [False, True])
    def test_complex_device_bounds(self, usm):
        # a complex host bound raises in int(), so a device one does too
        rng = default_rng(0)
        bound = dpnp.asarray([1 + 2j], dtype=dpnp.complex64)
        if usm:
            bound = dpnp.get_usm_ndarray(bound)
        for args in [(bound, 5), (0, bound)]:
            assert_raises_regex(
                TypeError, "Cannot cast array data", rng.integers, *args
            )

    def test_bytes(self):
        rng = default_rng(11)
        b = rng.bytes(10)
        assert isinstance(b, bytes) and len(b) == 10
        assert default_rng(11).bytes(10) == b

    @pytest.mark.parametrize(
        "low, high, size, kwargs",
        [
            (5, 5, 0, {}),
            (5, 5, (2, 0), {}),
            (6, 5, 0, {"endpoint": True}),
            (0, 300, 0, {"dtype": numpy.uint8}),
            ([5], [5], (0, 1), {}),
            ([1, 2, 3], 5, (0, 2), {}),
            ([], [], None, {}),
        ],
    )
    def test_empty_size(self, low, high, size, kwargs):
        # as in NumPy, an empty `size` checks neither bound
        expected = numpy.random.default_rng(0).integers(
            low, high, size=size, **kwargs
        )
        res = default_rng(0).integers(low, high, size=size, **kwargs)
        assert res.shape == expected.shape
        assert res.dtype == expected.dtype

        low, high = dpnp.asarray(low), dpnp.asarray(high)
        res = default_rng(0).integers(low, high, size=size, **kwargs)
        assert res.shape == expected.shape

    @pytest.mark.parametrize("usm_type", ["shared", "host"])
    def test_usm_type_follows_bounds(self, usm_type):
        # host bounds become temporaries of the device bound's USM type
        rng = default_rng(0)
        low = dpnp.zeros(3, dtype=dpnp.int64, usm_type=usm_type)
        res = rng.integers(low, [5, 6, 7])
        assert res.usm_type == usm_type
        assert rng.integers([0, 1, 2], 10).usm_type == "device"


@functools.lru_cache
def _zeta(a, n=10**5):
    """The Riemann zeta function, by a partial sum and Euler-Maclaurin."""
    k = numpy.arange(1, n, dtype=numpy.float64)
    return (k**-a).sum() + n ** (1 - a) / (a - 1) + 0.5 * n**-a


def _lchoose(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _xlog1py(x, y):
    """x * log1p(y), taking 0 * log(0) to be 0."""
    if x == 0:
        return 0.0
    return -math.inf if y == -1 else x * math.log1p(y)


# log-pmfs of the discrete distributions, for the support values k
_log_pmfs = {
    "poisson": lambda k, lam: k * math.log(lam) - lam - math.lgamma(k + 1),
    "binomial": lambda k, n, p: (
        _lchoose(n, k) + k * math.log(p) + _xlog1py(n - k, -p)
        if k <= n
        else -math.inf
    ),
    "negative_binomial": lambda k, n, p: (
        math.lgamma(k + n)
        - math.lgamma(k + 1)
        - math.lgamma(n)
        + n * math.log(p)
        + k * math.log1p(-p)
    ),
    "geometric": lambda k, p: (
        _xlog1py(k - 1, -p) + math.log(p) if k >= 1 else -math.inf
    ),
    "logseries": lambda k, p: (
        k * math.log(p) - math.log(k) - math.log(-math.log1p(-p))
        if k >= 1
        else -math.inf
    ),
    "zipf": lambda k, a: (
        -a * math.log(k) - math.log(_zeta(a)) if k >= 1 else -math.inf
    ),
    "hypergeometric": lambda k, g, b, s: (
        _lchoose(g, k) + _lchoose(b, s - k) - _lchoose(g + b, s)
        if max(0, s - b) <= k <= min(g, s)
        else -math.inf
    ),
}


@pytest.fixture(params=["double", "single"])
def discrete_precision(request, monkeypatch):
    """Run a test with both floating-point types of discrete sampling."""

    if request.param == "double" and not has_support_aspect64():
        pytest.skip("no fp64 support on the device")
    if request.param == "single":
        monkeypatch.setattr(
            Generator,
            "_discrete_float_type",
            lambda self: numpy.dtype(numpy.float32),
        )
    return request.param


class TestDiscreteMethods:
    cases = [
        ("poisson", (3.0,)),
        ("binomial", (10, 0.3)),
        ("negative_binomial", (5.0, 0.3)),
        ("geometric", (0.5,)),
        ("logseries", (0.6,)),
        ("zipf", (2.5,)),
        ("hypergeometric", (5, 7, 3)),
    ]

    @pytest.mark.parametrize("name, params", cases)
    def test_shape_dtype(self, name, params):
        rng = default_rng(0)
        meth = getattr(rng, name)

        res = meth(*params, size=(3, 4))
        assert isinstance(res, dpnp.ndarray)
        assert res.shape == (3, 4)
        assert res.dtype == dpnp.int64
        assert meth(*params).shape == ()
        assert meth(*params, size=0).shape == (0,)

        res = meth(*params, size=2, usm_type="host")
        assert res.usm_type == "host"

    @pytest.mark.parametrize(
        "name, params",
        [
            ("poisson", (0.5,)),
            ("poisson", (5.0,)),
            ("poisson", (10.0,)),
            ("poisson", (15.5,)),
            ("poisson", (100.0,)),
            ("binomial", (10, 0.3)),
            ("binomial", (20, 0.9)),
            ("binomial", (100, 0.4)),
            ("binomial", (1000, 0.5)),
            ("binomial", (5, 1.0)),
            # inversion with 1 - p rounding to 1, or up, in single precision
            ("binomial", (3 * 10**9, 1e-8)),
            ("binomial", (21428571, 1.4e-6)),
            ("negative_binomial", (5.0, 0.3)),
            ("negative_binomial", (0.5, 0.8)),
            ("negative_binomial", (100.0, 0.5)),
            ("geometric", (0.5,)),
            ("geometric", (0.9,)),
            ("geometric", (0.1,)),
            ("geometric", (1.0,)),
            ("logseries", (0.3,)),
            ("logseries", (0.9,)),
            ("zipf", (1.5,)),
            ("zipf", (2.5,)),
            ("zipf", (6.0,)),
            ("hypergeometric", (5, 7, 3)),
            ("hypergeometric", (7, 5, 10)),
            ("hypergeometric", (100, 200, 50)),
            ("hypergeometric", (1000, 5, 100)),
            ("hypergeometric", (300, 300, 590)),
        ],
    )
    def test_pmf(self, name, params, discrete_precision):
        n = 10**6
        res = dpnp.asnumpy(getattr(default_rng(3), name)(*params, size=n))
        counts = numpy.bincount(res[res < 10**4], minlength=1)

        for k in range(len(counts) + 1):
            prob = math.exp(_log_pmfs[name](k, *params))
            freq = counts[k] / n if k < len(counts) else 0.0
            # five standard errors of the frequency
            assert (
                abs(freq - prob) <= 5 * math.sqrt(prob * (1 - prob) / n) + 5e-6
            )

    @pytest.mark.parametrize(
        "name, params, mean, var",
        [
            ("poisson", (1e7,), 1e7, 1e7),
            ("poisson", (1e15,), 1e15, 1e15),
            ("binomial", (10**9, 0.3), 3e8, 2.1e8),
            ("binomial", (2**40, 0.5), 2.0**39, 2.0**38),
            ("binomial", (10**7, 1e-6), 10.0, 10.0),
            ("negative_binomial", (1e6, 0.5), 1e6, 2e6),
            ("geometric", (1e-6,), 1e6, (1 - 1e-6) / 1e-12),
            ("logseries", (0.999,), None, None),
            (
                "hypergeometric",
                (10**8, 3 * 10**8, 10**6),
                2.5e5,
                10**6 * 0.25 * 0.75 * (4e8 - 1e6) / (4e8 - 1),
            ),
            (
                "hypergeometric",
                (5 * 10**8, 4 * 10**8, 3 * 10**8),
                3e8 * 5 / 9,
                3e8 * (5 / 9) * (4 / 9) * 6e8 / (9e8 - 1),
            ),
        ],
    )
    def test_large_params(self, name, params, mean, var, discrete_precision):
        n = 10**6
        res = dpnp.asnumpy(getattr(default_rng(4), name)(*params, size=n))
        assert (res >= 0).all()
        # the draws are not limited to the integers of the compute type,
        # but for a deviation from the mean drawn by a float32 sampler
        # above about 2**22
        large = res[res >= 2**25]
        if large.size > 1000 and (
            discrete_precision == "double" or var < 2**44
        ):
            odd = (large % 2).mean()
            assert abs(odd - 0.5) <= 5 * math.sqrt(0.25 / large.size)
        if name == "logseries":
            p = params[0]
            mean = -p / ((1 - p) * math.log1p(-p))
            var = -p * (p + math.log1p(-p)) / ((1 - p) * math.log1p(-p)) ** 2
            # a heavy tail
            var_tol = 0.2
        else:
            var_tol = 5 * math.sqrt(10 / n)

        res = res.astype(numpy.float64)
        # the rounding of the parameter to the compute type
        eps = 2**-23 if discrete_precision == "single" else 2**-52
        assert abs(res.mean() - mean) <= 5 * math.sqrt(var / n) + eps * mean
        assert abs(res.var() - var) <= var_tol * var

    def test_poisson_ptrs_switch(self):
        # the hat of PTRS is fitted from lam = 10; at lam = 5 it would draw
        # 16 too rarely by 22 %, which test_pmf is too short to see
        n = 2 * 10**7
        res = default_rng(3).poisson(5.0, size=n)
        expected = n * math.exp(_log_pmfs["poisson"](16, 5.0))
        count = int((dpnp.asnumpy(res) == 16).sum())
        assert abs(count - expected) <= 5 * math.sqrt(expected)

    @pytest.mark.parametrize("device_p", [False, True])
    @pytest.mark.parametrize("n, p", [(100, 0.7), (1000, 0.9), (10**9, 0.7)])
    def test_binomial_reflection(self, n, p, device_p, discrete_precision):
        # BTRS for 1 - p, which the host gives only for a p on the host
        size = 10**6
        if device_p:
            single = discrete_precision == "single"
            p_arg = dpnp.asarray(p, dtype="f4" if single else "f8")
            p = float(p_arg)
        else:
            p_arg = p
        res = default_rng(7).binomial(n, p_arg, size=size)
        res = dpnp.asnumpy(res).astype(numpy.float64)
        mean, var = n * p, n * p * (1 - p)
        assert abs(res.mean() - mean) <= 5 * math.sqrt(var / size)
        assert abs(res.var() - var) <= 5 * var * math.sqrt(2 / size)

    @pytest.mark.parametrize("a", [1.1, 1.5])
    def test_zipf_tail(self, a, discrete_precision):
        # NumPy's (1 + 1/X)**(a - 1) - 1 rounds to 0 above 2**53, which makes
        # its tail too heavy for a close to 1; this is the Zipf distribution
        # truncated to INT64_MAX
        n, x = 2**20, 2**25
        # the sum of k**-a over k >= x, by Euler-Maclaurin
        tail = lambda x: x ** (1 - a) / (a - 1) + 0.5 * x**-a
        prob = (tail(x) - tail(2.0**63)) / (_zeta(a) - tail(2.0**63))
        res = dpnp.asnumpy(default_rng(7).zipf(a, size=n))
        count = (res >= x).sum()
        assert abs(count - n * prob) <= 5 * math.sqrt(n * prob * (1 - prob))

    def test_zipf_near_one(self, discrete_precision):
        # the uniform draw rounded near 1 to about 90 values, and 2**(a - 1)
        # - 1 to 1.44 times its value, which accepted every draw, as in NumPy
        dt = numpy.float32 if discrete_precision == "single" else numpy.float64
        a = float(numpy.nextafter(dt(1), dt(2)))
        res = dpnp.asnumpy(default_rng(3).zipf(a, size=10**5))
        assert numpy.unique(res).size > 10**4
        # P(X = k) is nearly 1 / k, so E[log(X)] is nearly
        # (log(N)**2 / 2 + gamma_1) / (log(N) + gamma), N = 2**63
        log_n = 63 * math.log(2)
        mean = (log_n**2 / 2 - 0.0728) / (log_n + 0.5772)
        assert abs(numpy.log(res).mean() - mean) < 0.2

    @pytest.mark.parametrize(
        "name, single, double",
        [
            ("geometric", 1e-8, 1e-17),
            ("logseries", 1 - 1e-9, 1 - 2.0**-53),
            ("zipf", 1.1, 1.02),
        ],
    )
    def test_large_values_parity(
        self, name, single, double, discrete_precision
    ):
        # every sample above 2**24 in single precision, or 2**53 in double,
        # was even, as the compute type holds no odd integers there
        if discrete_precision == "single":
            param, bound = single, 2**25
        else:
            param, bound = double, 2**54
        res = getattr(default_rng(11), name)(param, size=2 * 10**5)
        res = dpnp.asnumpy(res)
        large = res[res >= bound]
        assert large.size > 100
        for bit in range(2):
            odd = ((large >> bit) & 1).mean()
            assert abs(odd - 0.5) <= 5 * math.sqrt(0.25 / large.size)

    def test_edge_values(self, discrete_precision):
        rng = default_rng(5)
        assert (dpnp.asnumpy(rng.poisson(0.0, size=100)) == 0).all()
        assert (dpnp.asnumpy(rng.binomial(0, 0.5, size=100)) == 0).all()
        assert (dpnp.asnumpy(rng.binomial(7, 0.0, size=100)) == 0).all()
        assert (dpnp.asnumpy(rng.binomial(7, 1.0, size=100)) == 7).all()
        assert (dpnp.asnumpy(rng.geometric(1.0, size=100)) == 1).all()
        assert (dpnp.asnumpy(rng.logseries(0.0, size=100)) == 1).all()
        assert (dpnp.asnumpy(rng.zipf(1025.0, size=100)) == 1).all()
        assert (dpnp.asnumpy(rng.hypergeometric(5, 0, 3, size=100)) == 3).all()
        assert (dpnp.asnumpy(rng.hypergeometric(0, 5, 3, size=100)) == 0).all()
        assert (dpnp.asnumpy(rng.hypergeometric(5, 5, 10, size=100)) == 5).all()

        # values that do not fit an int64 are clamped or rejected
        res = dpnp.asnumpy(rng.geometric(1e-300, size=1000))
        assert (res > 0).all()
        res = dpnp.asnumpy(rng.zipf(1.0001, size=1000))
        assert (res > 0).all()

    def test_p_close_to_1(self, discrete_precision):
        # 1 - p was taken after p rounded to float32, which gave 0
        rng = default_rng(0)
        n = 3 * 10**9
        res = dpnp.asnumpy(rng.binomial(n, 1 - 1e-9, size=10**5))
        assert abs(n - res.mean() - 3.0) < 0.05
        res = dpnp.asnumpy(rng.negative_binomial(1e8, 1 - 1e-8, size=10**5))
        assert abs(res.mean() - 1.0) < 0.05
        res = dpnp.asnumpy(rng.negative_binomial(1e6, 1 - 1e-7, size=10**5))
        assert abs(res.mean() - 0.1) < 0.01
        # log1p(-p) of the largest float32 below 1 cut the tail short
        res = dpnp.asnumpy(rng.logseries(1 - 1e-9, size=10**5))
        ref = numpy.random.default_rng(0).logseries(1 - 1e-9, size=10**5)
        q = [numpy.quantile(x, 0.99) for x in (res, ref)]
        assert abs(numpy.log10(q[0] / q[1])) < 0.2

    def test_logseries_tail_p_close_to_1(self, discrete_precision):
        # log(q) was coarse for q next to 1, which made the tail 1.12 times
        # too heavy in double precision, as NumPy's
        n = 2 * 10**6
        res = default_rng(1).logseries(1 - 2.0**-53, size=n)
        count = int((dpnp.asnumpy(res) > 10**16).sum())
        # E1(-1e16 * log(p)) / -log(1 - p)
        prob = 0.0049794
        assert abs(count - n * prob) <= 5 * math.sqrt(n * prob)

    def test_geometric_search_stalls_float32(self, monkeypatch):
        # the first word gives the largest float32 uniform, which the sum of
        # the search never reached in float32, so the loop never ended
        monkeypatch.setattr(
            Generator,
            "_discrete_float_type",
            lambda self: numpy.dtype(numpy.float32),
        )
        bitgen = Philox4x3210(key=0, counter=38471471)
        res = int(Generator(bitgen).geometric(0.4, size=1)[0])
        assert 25 <= res <= 45

    @pytest.mark.parametrize(
        "name, params",
        [
            ("geometric", ([1e-300, 0.5],)),
            ("logseries", (1 - 1e-9,)),
            ("zipf", (1 + 1e-9,)),
            # NumPy's largest valid lam
            ("poisson", (2**63 - 1 - 10 * math.sqrt(2**63 - 1),)),
            # the rate rounds to 2**63 in float32
            ("negative_binomial", (2**60, 1 / 9 + 2e-9)),
        ],
    )
    def test_param_near_bound(self, name, params, discrete_precision):
        # rounding to float32 must not take a valid parameter out of bounds
        rng = default_rng(5)
        res = dpnp.asnumpy(getattr(rng, name)(*params, size=(100, 2)))
        assert (res > 0).all()

    def test_array_params(self, discrete_precision):
        rng = default_rng(6)
        lam = dpnp.asarray([1.0, 100.0, 1e6])
        res = rng.poisson(lam, size=(10**5, 3))
        assert_allclose(res.mean(axis=0), [1.0, 100.0, 1e6], rtol=0.02)

        res = rng.binomial([10, 1000], dpnp.asarray([[0.5], [0.1]]))
        assert res.shape == (2, 2)

        res = rng.hypergeometric(numpy.array([5, 500]), 5, [3, 7], size=(4, 2))
        assert res.shape == (4, 2)
        res = dpnp.asnumpy(res)
        assert (res[:, 0] <= 3).all() and (res[:, 1] <= 7).all()

        # integer parameters are truncated, as in NumPy
        res = dpnp.asnumpy(rng.binomial([2.9], 1.0, size=3))
        assert (res == 2).all()
        res = dpnp.asnumpy(rng.binomial(dpnp.asarray([2.9]), 1.0, size=3))
        assert (res == 2).all()

    def test_device_params_not_checked(self):
        # invalid parameters on the device give undefined values
        rng = default_rng(0)
        rng.poisson(dpnp.asarray([-1.0, numpy.nan]))
        rng.binomial(dpnp.asarray([-1]), 0.5)
        rng.zipf(dpnp.asarray([0.5, numpy.nan]))
        rng.hypergeometric(dpnp.asarray([10**10]), 1, 5)
        rng.normal(0, dpnp.asarray([-1.0]))

    def test_device_params_terminate(self):
        # the parameters on which the rejection samplers could loop forever
        # give INT64_MIN
        rng = default_rng(0)
        nan, inf = numpy.nan, numpy.inf
        int64_min = numpy.iinfo(numpy.int64).min
        finfo = numpy.finfo(dpnp.default_float_type(sycl_queue=rng.sycl_queue))
        fmax, tiny = float(finfo.max), float(finfo.tiny)

        res = rng.poisson(dpnp.asarray([inf, fmax, 2.0**63]), size=(8, 3))
        assert_array_equal(res, int64_min, strict=False)
        res = rng.binomial(5, dpnp.asarray([nan, -1.0, 2.0]), size=(8, 3))
        assert_array_equal(res, int64_min, strict=False)
        n = dpnp.asarray([2**40, -1], dtype=dpnp.int64)
        res = rng.hypergeometric(n, n.max(), 10**9, size=(8, 2))
        assert_array_equal(res, int64_min, strict=False)
        res = rng.logseries(dpnp.asarray([1.0, 2.0, inf, nan]), size=(8, 4))
        assert_array_equal(res, int64_min, strict=False)
        res = rng.zipf(dpnp.asarray([0.5, 1.0, -inf, nan]), size=(8, 4))
        assert_array_equal(res, int64_min, strict=False)
        rng.negative_binomial(dpnp.asarray([inf, nan]), 0.5)
        rng.noncentral_chisquare(1.0, dpnp.asarray([inf, nan]))
        rng.noncentral_f(1.0, 1.0, dpnp.asarray([inf, nan]))
        res = rng.multinomial(10, dpnp.asarray([nan, 0.5, nan]))
        assert res.shape == (3,)

        # a shape just below zero would reject nearly every draw
        shape = dpnp.asarray([-1e-8, -1e-12, -1e-30, -1.0])
        rng.negative_binomial(shape, 0.5)
        rng.noncentral_chisquare(shape, dpnp.asarray([1e-30] * 4))

        p = dpnp.asarray([nan, -0.0, -tiny, 0.0, -inf])
        res = rng.geometric(p, size=(8, 5))
        assert_array_equal(res, int64_min, strict=False)

    @pytest.mark.parametrize(
        "good, bad, sample",
        [
            (-1, 7, 3),
            (10**9, 1, 5),
            (5, -1, 3),
            (5, 10**9, 3),
            (5, 7, -1),
            (5, 7, 13),
        ],
        ids=[
            "good<0",
            "good>=1e9",
            "bad<0",
            "bad>=1e9",
            "sample<0",
            "sample>total",
        ],
    )
    def test_hypergeometric_device_guard(
        self, good, bad, sample, discrete_precision
    ):
        # each row fails one condition of the guard only
        rng = default_rng(5)
        args = [
            dpnp.asarray([v], dtype=dpnp.int64) for v in (good, bad, sample)
        ]
        res = rng.hypergeometric(*args, size=8)
        assert_array_equal(res, numpy.iinfo(numpy.int64).min, strict=False)

    def test_hypergeometric_largest_population(self, discrete_precision):
        n = 10**4
        good, bad, sample = 10**9 - 1, 10**9 - 1, 10**9
        total = good + bad
        mean = sample * good / total
        var = mean * (bad / total) * (total - sample) / (total - 1)
        res = default_rng(6).hypergeometric(good, bad, sample, size=n)
        res = dpnp.asnumpy(res).astype(numpy.float64)
        assert abs(res.mean() - mean) <= 5 * math.sqrt(var / n)

    def test_geometric_zero_uniform(self, discrete_precision):
        # the first word at this counter makes a single-precision uniform of
        # exactly 0, on which inversion gave 0, outside the support
        key, counter = 0x0123456789ABCDEF, 15060569
        assert _philox4x32x10(key, counter)[0] < 256
        rng = Generator(Philox4x3210(key=key, counter=counter))
        assert int(rng.geometric(0.1, size=1)[0]) >= 1

    def test_host_params_terminate(self, discrete_precision):
        # valid parameters on which rounding in single precision made every
        # draw of a rejection sampler fail
        rng = default_rng(0)
        res = rng.zipf([129.0, 200.0, 1024.0], size=(8, 3))
        assert_array_equal(res, 1, strict=False)
        res = rng.binomial([25 * 10**14, 10**17], [0.5, 0.05], size=(8, 2))
        mean = numpy.array([12.5e14, 5e15])
        assert_allclose(dpnp.asnumpy(res).mean(axis=0), mean, rtol=1e-3)
        res = rng.multinomial(10**16, [0.5, 0.5], size=4)
        assert_array_equal(res.sum(axis=-1), 10**16, strict=False)

    def test_device_integer_param_dtype(self):
        # floating-point arrays for integer parameters are converted, but
        # complex ones raise
        rng = default_rng(0)
        n = dpnp.full(4, 5.0, dtype=dpnp.default_float_type())
        res = rng.binomial(n, 0.5)
        assert res.dtype == dpnp.int64
        assert ((res >= 0) & (res <= 5)).all()
        assert_raises_regex(
            TypeError, "Cannot cast array data", rng.binomial, n * 1j, 0.5
        )


def _assert_same_error(np_call, dp_call):
    """Assert `dp_call` raises the same exception as `np_call`."""

    with pytest.raises(Exception) as np_exc:
        np_call()
    with pytest.raises(type(np_exc.value)) as dp_exc:
        dp_call()
    assert str(dp_exc.value) == str(np_exc.value)


class TestChecks:
    nan = numpy.nan

    @pytest.mark.parametrize(
        "name, args",
        [
            ("uniform", (2.0, 1.0)),
            ("uniform", ([2.0], [1.0])),
            ("uniform", (-1e308, 1e308)),
            ("uniform", ([-1e308], 1e308)),
            ("uniform", (0.0, nan)),
            ("uniform", ([0.0], nan)),
            ("normal", (0.0, -1.0)),
            ("normal", (0.0, -0.0)),
            ("normal", (0.0, [1.0, -1.0])),
            ("lognormal", (0.0, -1.0)),
            ("exponential", (-1.0,)),
            ("exponential", ([-1.0],)),
            ("standard_gamma", (-0.0,)),
            ("gamma", (1.0, -1.0)),
            ("gamma", ([-1.0], 1.0)),
            ("chisquare", (0.0,)),
            ("chisquare", ([1.0, 0.0],)),
            ("noncentral_chisquare", (0.0, 1.0)),
            ("noncentral_chisquare", (1.0, -1.0)),
            ("standard_t", (0.0,)),
            ("f", (0.0, 1.0)),
            ("f", (1.0, [0.0])),
            ("noncentral_f", (0.0, 1.0, 1.0)),
            ("noncentral_f", (1.0, 0.0, 1.0)),
            ("noncentral_f", (1.0, 1.0, -1.0)),
            ("beta", (0.0, 1.0)),
            ("beta", (1.0, [0.0])),
            ("pareto", (0.0,)),
            ("power", (0.0,)),
            ("weibull", (-1.0,)),
            ("weibull", (-0.0,)),
            ("rayleigh", (-1.0,)),
            ("laplace", (0.0, -1.0)),
            ("gumbel", (0.0, -1.0)),
            ("logistic", (0.0, -1.0)),
            ("wald", (0.0, 1.0)),
            ("wald", (1.0, 0.0)),
            ("wald", ([1.0], [0.0])),
            ("vonmises", (0.0, -1.0)),
            ("triangular", (1.0, 0.0, 2.0)),
            ("triangular", (0.0, 2.0, 1.0)),
            ("triangular", (1.0, 1.0, 1.0)),
            ("triangular", ([0.0, 1.0], 1.0, [2.0, 1.0])),
            ("poisson", (-1.0,)),
            ("poisson", (nan,)),
            ("poisson", ([nan],)),
            ("poisson", ([-1.0],)),
            ("poisson", (1e19,)),
            ("poisson", ([1e19],)),
            ("binomial", (-1, 0.5)),
            ("binomial", ([-1], 0.5)),
            ("binomial", (5, 1.5)),
            ("binomial", (5, nan)),
            ("binomial", ([5], [nan])),
            ("binomial", (nan, 0.5)),
            ("binomial", (-1, 2.0)),
            ("negative_binomial", (0.0, 0.5)),
            ("negative_binomial", (nan, 0.5)),
            ("negative_binomial", ([nan], 0.5)),
            ("negative_binomial", (1.0, 0.0)),
            ("negative_binomial", (1.0, [1.5])),
            ("negative_binomial", (-1.0, 2.0)),
            ("negative_binomial", (1e20, 1e-10)),
            ("negative_binomial", ([1e20], 1e-10)),
            ("geometric", (0.0,)),
            ("geometric", (1.5,)),
            ("geometric", ([nan],)),
            ("logseries", (1.0,)),
            ("logseries", (-0.1,)),
            ("logseries", (nan,)),
            ("logseries", ([nan],)),
            ("zipf", (1.0,)),
            ("zipf", (nan,)),
            ("zipf", ([nan],)),
            ("hypergeometric", (10**9, 1, 1)),
            ("hypergeometric", (1, [10**9], 1)),
            ("hypergeometric", (1, 2, 4)),
            ("hypergeometric", ([1], 2, 4)),
            ("hypergeometric", (-1, 5, 3)),
            ("hypergeometric", (5, -1, 3)),
            ("hypergeometric", (5, 3, -1)),
            ("hypergeometric", ([5], [3], [-1])),
            ("hypergeometric", (nan, 3, 1)),
            ("binomial", ([nan], 0.5)),
            ("hypergeometric", (5, [nan], 1)),
            ("dirichlet", ([-1.0, 1.0],)),
            ("dirichlet", ([[1.0, 2.0]],)),
            ("dirichlet", (1.0,)),
            ("multinomial", (5, 0.5)),
            ("multinomial", (5, [])),
            ("multinomial", (5, [0.7, 0.7, 0.1])),
            ("multinomial", (5, [[0.7, 0.7, 0.1]])),
            ("multinomial", (-1, [0.2, 0.8])),
            ("multinomial", (5, [-0.1, 1.1])),
            ("multinomial", (5, [nan, 1.0])),
            ("multivariate_hypergeometric", ([1, 2], 5, None, "x")),
            ("multivariate_hypergeometric", ([1, 2], 1.5)),
            ("multivariate_hypergeometric", ([1, 2], -1)),
            ("multivariate_hypergeometric", ([1.0, 2.0], 1)),
            ("multivariate_hypergeometric", ([[1, 2]], 1)),
            ("multivariate_hypergeometric", ([1, -2], 1)),
            ("multivariate_hypergeometric", ([1, 2], 4)),
            ("multivariate_hypergeometric", ([10**9], 1)),
            ("multivariate_hypergeometric", ([1, 2], 2**63)),
            ("multivariate_hypergeometric", ([[1], [2, 3]], 1)),
            ("multivariate_hypergeometric", ([2**62, 2**62], 1)),
            ("multivariate_normal", ([[0.0, 0.0]], numpy.eye(2))),
            ("multivariate_normal", ([0.0, 0.0], [1.0, 1.0])),
            ("multivariate_normal", ([0.0, 0.0], numpy.ones((2, 3)))),
            ("multivariate_normal", ([0.0, 0.0], numpy.eye(3))),
            ("multivariate_normal", ([0j, 0.0], numpy.eye(2))),
            ("multivariate_normal", ([0.0, 0.0], numpy.eye(2), None, "x")),
            (
                "multivariate_normal",
                ([0.0, 0.0], [[1.0, 2.0], [2.0, 1.0]], None, "raise"),
            ),
            ("permutation", (1.5,)),
            ("permutation", (numpy.zeros(()),)),
            ("permutation", (numpy.zeros((2, 3)), 2)),
            ("choice", (0,)),
            ("choice", (-1,)),
            ("choice", (1.5,)),
            ("choice", (numpy.array(1.5),)),
            ("choice", ([],)),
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
            # complex and object arrays do not cast safely to float64
            ("normal", (numpy.arange(3) * 1j,)),
            ("normal", (numpy.array(1j),)),
            ("normal", (0.0, numpy.array([1.0, None], dtype=object))),
            ("normal", ([1j, 2j],)),
            ("uniform", (numpy.array([1j]), 2.0)),
            ("uniform", (0.0, numpy.array(2j))),
            ("choice", (2, None, True, numpy.array([0.5, 0.5j]))),
            ("multinomial", (5, numpy.array([0.5, 0.5j]))),
            ("multinomial", (5, numpy.array([0.5, 0.5], dtype=object))),
            ("dirichlet", (numpy.array([1.0, 1j]),)),
            ("dirichlet", (numpy.array([1.0, 2.0], dtype=object),)),
            # above 1 only in float64, which NumPy's message tells of
            (
                "multinomial",
                (
                    5,
                    numpy.array(
                        [0.5, numpy.nextafter(numpy.float32(0.5), 1), 0.0],
                        dtype=numpy.float32,
                    ),
                ),
            ),
            (
                "multinomial",
                (
                    5,
                    numpy.array(
                        [[0.5, numpy.nextafter(numpy.float32(0.5), 1), 0.0]],
                        dtype=numpy.float32,
                    ),
                ),
            ),
            ("binomial", (5, None)),
            ("triangular", (0.0, None, 2.0)),
            ("exponential", ("x",)),
            ("exponential", (1j,)),
            ("negative_binomial", (None, 0.5)),
            ("binomial", (None, [0.5])),
            # NumPy arrays for integer parameters must cast safely to int64
            ("binomial", (numpy.array([5.5]), 0.5)),
            ("binomial", (numpy.array(5.5), 0.5)),
            ("binomial", (numpy.array([5], dtype=numpy.uint64), 0.5)),
            ("hypergeometric", (numpy.array([5.0]), 3, 2)),
            ("integers", (1, [0, 1])),
            ("integers", ([0, 1], 1)),
            ("integers", (0, [0, 1])),
            ("integers", (0, [-1, 1], None, numpy.int64, True)),
            ("integers", ([-1], 3, None, numpy.uint8)),
            ("integers", ([0], 256, None, numpy.uint8, True)),
            # a list holding 2**63 is float64, where 2**63 - 1 rounds up
            ("integers", (0, [2**63 - 1, 2**63], None, numpy.int64, True)),
            ("integers", ([-1, 0], [2**63, 5], None, numpy.int64, True)),
            ("integers", (0, [numpy.inf], None, numpy.int64)),
        ],
    )
    @pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
    def test_same_as_numpy(self, name, args):
        np_rng = numpy.random.default_rng(0)
        rng = default_rng(0)
        _assert_same_error(
            lambda: getattr(np_rng, name)(*args),
            lambda: getattr(rng, name)(*args),
        )

    @pytest.mark.parametrize(
        "args, device",
        [
            ((1.0, 0.0, 2.0), 2),
            ((0.0, 2.0, 1.0), 0),
            ((1.0, 1.0, 1.0), 1),
            (([0.0, 1.0], 1.0, [2.0, 1.0]), 1),
        ],
    )
    def test_triangular_host_checks_with_device_param(self, args, device):
        # the host parameters are compared even with one on the device
        dp_args = list(args)
        dp_args[device] = dpnp.asarray(args[device])
        _assert_same_error(
            lambda: numpy.random.default_rng(0).triangular(*args),
            lambda: default_rng(0).triangular(*dp_args),
        )

    def test_triangular_left_above_right_device_mode(self):
        # invalid for any mode, so the host values are enough to reject it
        mode = dpnp.asarray(1.0)
        with pytest.raises(ValueError, match="left > right"):
            default_rng(0).triangular(3.0, mode, 0.0)

    @pytest.mark.parametrize(
        "name, args",
        [
            ("binomial", (2**63, 0.5)),
            ("binomial", ([2**63], 0.5)),
            ("binomial", (numpy.float64(2**63), 0.5)),
            ("hypergeometric", (2**63, 1, 1)),
            ("hypergeometric", (1, 1, [-(2**63) - 1])),
        ],
    )
    def test_int64_overflow_as_numpy(self, name, args):
        # the text names a C type, which depends on the platform
        with pytest.raises(OverflowError):
            getattr(numpy.random.default_rng(0), name)(*args)
        with pytest.raises(OverflowError):
            getattr(default_rng(0), name)(*args)

    @pytest.mark.parametrize(
        "args", [(2**63, 1j), ([2**63], [1j]), (1.5j, 1j), (-1, 2.0)]
    )
    def test_binomial_conversion_order(self, args):
        # NumPy converts p before n, and checks them after both
        _assert_same_error(
            lambda: numpy.random.default_rng(0).binomial(*args),
            lambda: default_rng(0).binomial(*args),
        )

    @pytest.mark.parametrize(
        "name, args",
        [
            ("normal", (None, [1.0, 2.0])),
            ("laplace", (0.0, [None, 1.0])),
            ("gamma", (None, [1.0, 2.0])),
            ("triangular", (None, [1.0, 2.0], 3.0)),
        ],
    )
    def test_none_with_array_is_nan(self, name, args):
        # as in NumPy, None is NaN when another parameter is an array
        res = getattr(default_rng(0), name)(*args)
        assert dpnp.isnan(res).any()

    def test_multivariate_hypergeometric_method(self):
        _assert_same_error(
            lambda: numpy.random.default_rng(0).multivariate_hypergeometric(
                [10**9], 1, method="x"
            ),
            lambda: default_rng(0).multivariate_hypergeometric(
                [10**9], 1, method="x"
            ),
        )
        # unlike NumPy, the count method is limited as the marginals one is
        assert_raises_regex(
            ValueError,
            'When method is "count", sum',
            default_rng(0).multivariate_hypergeometric,
            [10**9],
            1,
            method="count",
        )

    def test_multivariate_normal_method(self):
        _assert_same_error(
            lambda: numpy.random.default_rng(0).multivariate_normal(
                [0.0], [[1.0]], method="x"
            ),
            lambda: default_rng(0).multivariate_normal(
                [0.0], [[1.0]], method="x"
            ),
        )

    def test_shuffle(self):
        np_rng = numpy.random.default_rng(0)
        rng = default_rng(0)
        _assert_same_error(
            lambda: np_rng.shuffle(numpy.zeros(())),
            lambda: rng.shuffle(dpnp.zeros(())),
        )
        _assert_same_error(
            lambda: np_rng.shuffle(numpy.zeros(3), axis=1),
            lambda: rng.shuffle(dpnp.zeros(3), axis=1),
        )
        assert_raises(TypeError, rng.shuffle, [1, 2, 3])
        assert_raises(TypeError, rng.shuffle, numpy.arange(3))

    def test_permuted(self):
        np_rng = numpy.random.default_rng(0)
        rng = default_rng(0)
        _assert_same_error(
            lambda: np_rng.permuted(numpy.zeros(())),
            lambda: rng.permuted(dpnp.zeros(())),
        )
        _assert_same_error(
            lambda: np_rng.permuted(numpy.zeros(3), axis=1),
            lambda: rng.permuted(dpnp.zeros(3), axis=1),
        )
        _assert_same_error(
            lambda: np_rng.permuted(numpy.zeros(3), out=numpy.zeros(4)),
            lambda: rng.permuted(dpnp.zeros(3), out=dpnp.zeros(4)),
        )
        assert_raises(
            TypeError, rng.permuted, dpnp.zeros(3), out=numpy.zeros(3)
        )
        _assert_same_error(
            lambda: np_rng.permuted(
                numpy.zeros(3, dtype=numpy.float32),
                out=numpy.zeros(3, dtype=numpy.int32),
            ),
            lambda: rng.permuted(
                dpnp.zeros(3, dtype=dpnp.float32),
                out=dpnp.zeros(3, dtype=dpnp.int32),
            ),
        )

    def test_choice_axis(self):
        # NumPy raises IndexError, and AxisError is one
        assert_raises(IndexError, default_rng(0).choice, [1, 2], axis=1)

    def test_cholesky_not_positive_definite(self):
        rng = default_rng(0)
        assert_raises(
            dpnp.linalg.LinAlgError,
            rng.multivariate_normal,
            [0.0, 0.0],
            [[1.0, 2.0], [2.0, 1.0]],
            method="cholesky",
        )

    def test_not_positive_semidefinite_warns(self):
        rng = default_rng(0)
        cov = [[1.0, 2.0], [2.0, 1.0]]
        for method in ("svd", "eigh"):
            with pytest.warns(
                RuntimeWarning, match="positive-semidefinite"
            ) as w:
                rng.multivariate_normal([0.0, 0.0], cov, method=method)
            assert w[0].filename == __file__
            rng.multivariate_normal(
                [0.0, 0.0], cov, check_valid="ignore", method=method
            )


class TestMultivariate:
    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize(
        "alpha",
        [
            [0.5, 1.0, 2.0],
            [0.01, 0.05, 0.02],
            [3.0],
            [0.0, 1.0, 0.5],
            # gamma variates that underflow in single precision
            [0.1, 0.0],
            [0.2, 0.15],
            [0.5, 0.4],
            [0.6, 0.5],
        ],
    )
    def test_dirichlet(self, alpha, dtype):
        n = 10**5
        res = default_rng(7).dirichlet(alpha, size=(n, 2), dtype=dtype)
        assert res.shape == (n, 2, len(alpha))
        assert res.dtype == dtype
        res = dpnp.asnumpy(res).reshape(-1, len(alpha)).astype(numpy.float64)
        assert ((res >= 0) & (res <= 1)).all()
        assert_allclose(res.sum(axis=-1), numpy.ones(2 * n), rtol=1e-5)

        alpha = numpy.asarray(alpha)
        a0 = alpha.sum()
        mean = alpha / a0
        var = mean * (1 - mean) / (a0 + 1)
        assert (
            abs(res.mean(axis=0) - mean) <= 5 * numpy.sqrt(var / (2 * n))
        ).all()

    @pytest.mark.parametrize(
        "alpha, dtype, kernels",
        [
            ([0.05] * 30, dpnp.float32, [ri._gamma, ri._exponential]),
            ([0.5, 0.4], dpnp.float32, [ri._gamma, ri._exponential]),
            ([0.5] * 3, dpnp.float32, [ri._gamma]),
            ([0.5, 0.4], dpnp.float64, [ri._gamma]),
            ([0.05] * 30, dpnp.float64, [ri._gamma, ri._exponential]),
        ],
    )
    def test_dirichlet_kernel(self, monkeypatch, alpha, dtype, kernels):
        # where gamma variates underflow, their logarithms are taken
        if dtype == dpnp.float64 and not has_support_aspect64():
            pytest.skip("fp64 is required")

        launched = []
        float_sample = Generator._float_sample

        def _recorded(self, fn, *args, **kwargs):
            launched.append(fn)
            return float_sample(self, fn, *args, **kwargs)

        monkeypatch.setattr(Generator, "_float_sample", _recorded)
        default_rng(0).dirichlet(alpha, size=4, dtype=dtype)
        assert launched == kernels

    def test_dirichlet_float32_small_components(self):
        # a stick broken in float32 rounds 4.7% of these components to 0
        alpha = [0.2, 0.15]
        res = default_rng(1).dirichlet(alpha, size=10**5, dtype=dpnp.float32)
        res = dpnp.asnumpy(res)
        assert (res == 0).mean() < 1e-3
        assert (abs(res.sum(axis=-1, dtype=numpy.float64) - 1) < 1e-6).all()

    @pytest.mark.skipif(not has_support_aspect64(), reason="fp64 is required")
    def test_dirichlet_float64_small_components(self):
        # NumPy's stick rounded 8.7% of the last components to 0, where
        # about 1e-15 are below the float64 range
        res = default_rng(0).dirichlet([0.05] * 5, size=10**5)
        assert float((res == 0).mean()) < 1e-4

    @pytest.mark.parametrize(
        "alpha", [[0.5, 1e-50], [1e-50, 0.2, 0.0], [1e-50, 1e-60]]
    )
    def test_dirichlet_float32_below_range(self, alpha):
        # alpha below the float32 range is 0
        nonzero = numpy.asarray(alpha, dtype=numpy.float32) > 0
        res = default_rng(0).dirichlet(alpha, size=3, dtype=dpnp.float32)
        expected = numpy.tile(nonzero, (3, 1)).astype(numpy.float32)
        assert_array_equal(dpnp.asnumpy(res), expected)

    @pytest.mark.parametrize("dtype", float_dtypes)
    def test_dirichlet_tiny_alpha(self, dtype):
        # E / alpha overflows, and bounding it split every row in half
        tiny = 1e-40 if dtype == dpnp.float32 else 1e-320
        alpha = [tiny, tiny]
        res = default_rng(0).dirichlet(alpha, size=10**4, dtype=dtype)
        res = dpnp.asnumpy(res)
        assert (res.max(axis=1) == 1).all()
        assert abs(res[:, 0].mean() - 0.5) < 0.05

    @pytest.mark.parametrize("dtype", float_dtypes)
    def test_dirichlet_huge_alpha(self, dtype):
        # the sum of the gamma variates overflowed, giving rows of 0
        alpha = [0.3 * float(numpy.finfo(dtype).max)] * 4
        res = default_rng(0).dirichlet(alpha, size=3, dtype=dtype)
        assert_allclose(res, numpy.full((3, 4), 0.25, dtype=dtype), rtol=1e-6)

    @pytest.mark.parametrize("usm_type", ["device", "host"])
    def test_dirichlet_alpha_above_float32(self, usm_type):
        # alpha above the float32 range was inf in the kernel, giving NaN rows
        f32 = numpy.float32
        rng = default_rng(0)
        res = rng.dirichlet([1e39, 1e39], size=3, dtype=f32, usm_type=usm_type)
        assert res.usm_type == usm_type
        assert_array_equal(res, numpy.full((3, 2), 0.5, dtype=f32))

        # the other components are their gamma variates over sum(alpha)
        n = 10**4
        res = rng.dirichlet([1e38, 7e38, 100.0, 0.0], size=n, dtype=f32)
        assert_array_equal(res[:, :2], numpy.tile(f32([0.125, 0.875]), (n, 1)))
        assert (res[:, 3] == 0).all()
        g = dpnp.asnumpy(res[:, 2]).astype(numpy.float64) * 8e38
        assert abs(g.mean() - 100.0) < 5 * numpy.sqrt(100.0 / n)

    def test_dirichlet_float32_one_nonzero_alpha(self):
        # a zero gamma variate gave a NaN row, here once in 2**24
        alpha = [1e-8, 0.0]
        res = default_rng(1).dirichlet(alpha, size=2**24, dtype=dpnp.float32)
        assert bool((res[:, 0] == 1).all() & (res[:, 1] == 0).all())

    @pytest.mark.parametrize(
        "alpha", [[0.0], [0.0, 0.0], [0.05, 0.0], [0.0, 0.0, 0.05], [0.0, 2.0]]
    )
    def test_dirichlet_degenerate(self, alpha):
        expected = numpy.random.default_rng(0).dirichlet(alpha)
        res = default_rng(0).dirichlet(alpha, size=3)
        assert_allclose(res, numpy.tile(expected, (3, 1)), rtol=1e-15)

    def test_complex_device_dirichlet(self):
        alpha = dpnp.asarray([1 + 1j, 2], dtype=dpnp.complex64)
        with assert_raises_regex(TypeError, "Cannot cast"):
            default_rng(0).dirichlet(alpha)

    def test_dirichlet_shapes(self):
        rng = default_rng(0)
        assert rng.dirichlet([1.0, 2.0]).shape == (2,)
        assert rng.dirichlet([]).shape == (0,)
        assert rng.dirichlet([], size=3).shape == (3, 0)
        assert rng.dirichlet(dpnp.asarray([1.0, 2.0]), size=3).shape == (3, 2)
        res = dpnp.asnumpy(rng.dirichlet([1.0, numpy.nan], size=3))
        assert numpy.isnan(res).all()

    def test_multinomial(self, discrete_precision):
        n = 10**5
        pvals = [0.2, 0.3, 0.0, 0.5]
        res = default_rng(8).multinomial(100, pvals, size=n)
        assert res.shape == (n, 4)
        assert res.dtype == dpnp.int64
        res = dpnp.asnumpy(res)
        assert (res.sum(axis=1) == 100).all()
        assert (res[:, 2] == 0).all()

        p = numpy.asarray(pvals)
        assert (
            abs(res.mean(axis=0) - 100 * p)
            <= 5 * numpy.sqrt(100 * p * (1 - p) / n) + 1e-12
        ).all()
        assert_allclose(
            res.var(axis=0), 100 * p * (1 - p), rtol=0.05, atol=1e-12
        )

    def test_complex_device_multinomial(self):
        pvals = dpnp.asarray([0.5, 0.5 + 1j], dtype=dpnp.complex64)
        with assert_raises_regex(TypeError, "Cannot cast"):
            default_rng(0).multinomial(5, pvals)

    def test_multinomial_shapes(self, discrete_precision):
        rng = default_rng(9)
        assert rng.multinomial(5, [0.5, 0.5]).shape == (2,)
        assert rng.multinomial(5, [0.5, 0.5], size=(3, 2)).shape == (3, 2, 2)
        assert rng.multinomial([3, 5], [0.2, 0.8], size=(4, 2)).shape == (
            4,
            2,
            2,
        )

        n = [[1], [20]]
        pvals = [[0.5, 0.5], [0.2, 0.8], [0.0, 1.0]]
        for pv in (pvals, dpnp.asarray(pvals)):
            res = rng.multinomial(n, pv)
            assert res.shape == (2, 3, 2)
            res = dpnp.asnumpy(res)
            assert_array_equal(res.sum(axis=-1), numpy.broadcast_to(n, (2, 3)))
            assert (res[:, 2, 0] == 0).all()

        res = rng.multinomial(dpnp.asarray([4, 7]), [0.3, 0.7])
        assert_array_equal(res.sum(axis=-1), [4, 7])
        assert_raises(ValueError, rng.multinomial, [3, 5], [0.2, 0.8], size=3)

    def test_multinomial_usm_type_of_params(self, monkeypatch):
        bitgen = Philox4x3210(0)
        fill = bitgen._fill
        usm_types = set()

        def _recorded(kernel, params, result, **kwargs):
            usm_types.update(
                p.usm_type for p in params if isinstance(p, dpnp.ndarray)
            )
            return fill(kernel, params, result, **kwargs)

        monkeypatch.setattr(bitgen, "_fill", _recorded)
        pvals = numpy.full((2, 3), 1 / 3)
        Generator(bitgen).multinomial([5, 6], pvals, usm_type="host")
        assert usm_types == {"host"}

    @pytest.mark.parametrize("batched", [False, True])
    def test_multinomial_p_close_to_1(self, batched, discrete_precision):
        # the complement of a host p was taken after p rounded to float32,
        # which gave 0 for batched pvals
        n = 10**4
        pvals = [1 - 1e-8, 1e-8]
        size = (n, 1) if batched else n
        if batched:
            pvals = [pvals]
        res = default_rng(0).multinomial(10**9, pvals, size=size)
        res = dpnp.asnumpy(res).reshape(n, 2)
        assert abs(res[:, 1].mean() - 10.0) < 5 * numpy.sqrt(10.0 / n)

    @pytest.mark.skipif(
        not has_support_aspect64(), reason="fp64 is required for 1e-16"
    )
    @pytest.mark.parametrize("on_device", [False, True])
    def test_multinomial_p_close_to_1_float64(self, on_device):
        # 1 - p of the rounded conditional p of the second category gave the
        # last one 100 trials on average
        n = 10**4
        pvals = numpy.array([0.1, numpy.nextafter(0.9, 0), 1e-16])
        mean = 10**18 * (0.9 - pvals[1])
        if on_device:
            pvals = dpnp.asarray(pvals)
        res = default_rng(0).multinomial(10**18, pvals, size=n)
        res = dpnp.asnumpy(res)
        assert abs(res[:, 2].mean() - mean) < 5 * numpy.sqrt(mean / n)

    @pytest.mark.parametrize("q_size", [2, 4])
    def test_multinomial_complements_unlike_pvals(self, q_size):
        p = dpnp.get_usm_ndarray(dpnp.full(4, 0.25, dtype=dpnp.float32))
        q_dt = dpnp.float32 if q_size == 2 else dpnp.int64
        qv = dpnp.get_usm_ndarray(dpnp.zeros(q_size, dtype=q_dt))
        res = dpnp.get_usm_ndarray(dpnp.empty((2, 4), dtype=dpnp.int64))
        q = res.sycl_queue
        assert_raises_regex(
            ValueError,
            "size and type of pvals",
            ri._multinomial,
            q,
            int(ri.engine_id.philox4x32x10),
            [1],
            0,
            0,
            [10, p, qv],
            res,
            double_precision=False,
            depends=dpu.SequentialOrderManager[q].submitted_events,
        )

    @pytest.mark.parametrize("method", ["marginals", "count"])
    @pytest.mark.parametrize("nsample", [0, 7, 25, 45, 60])
    def test_multivariate_hypergeometric(
        self, method, nsample, discrete_precision
    ):
        n = 10**5
        colors = numpy.array([10, 20, 0, 30])
        res = default_rng(10).multivariate_hypergeometric(
            colors, nsample, size=n, method=method
        )
        assert res.shape == (n, 4)
        assert res.dtype == dpnp.int64
        res = dpnp.asnumpy(res)
        assert (res.sum(axis=1) == nsample).all()
        assert ((res >= 0) & (res <= colors)).all()

        total = colors.sum()
        p = colors / total
        mean = nsample * p
        var = mean * (1 - p) * (total - nsample) / (total - 1)
        assert (
            abs(res.mean(axis=0) - mean) <= 5 * numpy.sqrt(var / n) + 1e-12
        ).all()

    def test_multivariate_hypergeometric_shapes(self):
        rng = default_rng(0)
        assert rng.multivariate_hypergeometric([1, 2], 2).shape == (2,)
        assert rng.multivariate_hypergeometric([], 0).shape == (0,)
        assert rng.multivariate_hypergeometric([], 0, size=3).shape == (3, 0)
        res = rng.multivariate_hypergeometric(
            dpnp.asarray([3, 4]), 7, size=(2, 3)
        )
        assert res.shape == (2, 3, 2)
        assert (dpnp.asnumpy(res) == [3, 4]).all()

    @pytest.mark.parametrize("dtype", float_dtypes)
    @pytest.mark.parametrize("method", ["svd", "eigh", "cholesky"])
    def test_multivariate_normal(self, method, dtype):
        n = 10**5
        mean = numpy.array([1.0, -2.0, 3.0])
        cov = numpy.array([[2.0, 0.5, 0.0], [0.5, 1.0, -0.3], [0.0, -0.3, 0.5]])
        res = default_rng(11).multivariate_normal(
            mean, cov, size=(n, 2), method=method, dtype=dtype
        )
        assert res.shape == (n, 2, 3)
        assert res.dtype == dtype
        res = dpnp.asnumpy(res).reshape(-1, 3).astype(numpy.float64)
        assert_allclose(res.mean(axis=0), mean, atol=0.02)
        assert_allclose(numpy.cov(res.T), cov, atol=0.02)

    def test_multivariate_normal_shapes(self):
        rng = default_rng(0)
        mean = dpnp.zeros(2)
        cov = dpnp.eye(2)
        assert rng.multivariate_normal(mean, cov).shape == (2,)
        assert rng.multivariate_normal(mean, cov, size=3).shape == (3, 2)
        assert rng.multivariate_normal([0.0], [[1.0]], size=0).shape == (0, 1)
        res = rng.multivariate_normal(
            [0.0, 0.0], [[1.0, 0.0], [0.0, 0.0]], size=100
        )
        assert (dpnp.asnumpy(res)[:, 1] == 0).all()
        res = rng.multivariate_normal(mean, cov, size=2, usm_type="host")
        assert res.usm_type == "host"


class TestPermutations:
    def test_permutation(self):
        rng = default_rng(12)
        res = rng.permutation(10)
        assert res.dtype == dpnp.int64
        assert_array_equal(numpy.sort(dpnp.asnumpy(res)), numpy.arange(10))
        assert rng.permutation(-3).shape == (0,)
        assert rng.permutation(0).shape == (0,)

        x = dpnp.arange(12).reshape(3, 4)
        res = rng.permutation(x)
        assert_array_equal(numpy.sort(dpnp.asnumpy(res), axis=0), x)
        # the rows are moved whole
        assert (
            dpnp.asnumpy(res)[:, 1:] - dpnp.asnumpy(res)[:, :1] == [1, 2, 3]
        ).all()

        res = dpnp.asnumpy(rng.permutation(x, axis=-1))
        assert (res[1:] - res[:1] == [[4], [8]]).all()

        res = rng.permutation([1.5, 2.5, 3.5])
        assert isinstance(res, dpnp.ndarray)
        assert_array_equal(numpy.sort(dpnp.asnumpy(res)), [1.5, 2.5, 3.5])

        # a copy is returned
        x = dpnp.arange(5)
        rng.permutation(x)[...] = 0
        assert_array_equal(x, dpnp.arange(5))

    def test_permutation_uniform(self):
        # all 6 permutations of 3 values are equally likely
        rng = default_rng(13)
        # every call waits for the device, which is slow on a CPU device
        n = 1200
        keys = [tuple(dpnp.asnumpy(rng.permutation(3))) for _ in range(n)]
        _, counts = numpy.unique(keys, axis=0, return_counts=True)
        assert len(counts) == 6
        assert (abs(counts - n / 6) < 5 * numpy.sqrt(n / 6)).all()

    def test_permutation_from_equal_random_bits(self):
        # permutation's own keys have too many random bits to tie, so give
        # the kernel rows of equal ones, which it has to shuffle
        rows, n = 60000, 6
        keys = dpnp.tile(dpnp.arange(n, dtype=dpnp.uint32), (rows, 1))
        res = dpnp.empty((rows, n), dtype=dpnp.int64)
        bitgen = Philox4x3210(0)
        bitgen._fill(ri._permutation_from_keys, (keys, 3, n), res)
        res = dpnp.asnumpy(res)
        assert (numpy.sort(res, axis=1) == numpy.arange(n)).all()
        for col in (0, n - 1):
            counts = numpy.bincount(res[:, col], minlength=n)
            assert (abs(counts - rows / n) < 5 * numpy.sqrt(rows / n)).all()

    def test_permutation_radix_sort(self):
        # rows of 2**16 elements and more take the radix sort
        n = 2**16 + 1
        res = dpnp.asnumpy(default_rng(13).permutation(n))
        assert_array_equal(numpy.sort(res), numpy.arange(n))
        assert (res != numpy.arange(n)).any()

    def test_shuffle(self):
        rng = default_rng(14)
        x = dpnp.arange(20)
        assert rng.shuffle(x) is None
        assert not (x == dpnp.arange(20)).all()
        assert_array_equal(numpy.sort(dpnp.asnumpy(x)), numpy.arange(20))

        x = dpnp.arange(12).reshape(3, 4)
        rng.shuffle(x, axis=1)
        res = dpnp.asnumpy(x)
        assert (res[1:] - res[:1] == [[4], [8]]).all()

        x = dpt.arange(20)
        assert rng.shuffle(x) is None
        assert_array_equal(numpy.sort(dpt.asnumpy(x)), numpy.arange(20))

    def test_permuted(self):
        rng = default_rng(15)
        x = dpnp.arange(24).reshape(4, 6)
        res = dpnp.asnumpy(rng.permuted(x))
        assert res.shape == (4, 6)
        assert_array_equal(numpy.sort(res, axis=None), numpy.arange(24))

        res = dpnp.asnumpy(rng.permuted(x, axis=1))
        assert_array_equal(numpy.sort(res, axis=1), x)
        # the rows are shuffled independently
        assert len({tuple(r - r.min()) for r in res}) > 1

        out = dpnp.empty((4, 6), dtype=dpnp.float32)
        res = rng.permuted(x.astype(dpnp.int16), axis=0, out=out)
        assert res is out
        assert_array_equal(
            numpy.sort(dpnp.asnumpy(out), axis=0), x, strict=False
        )

        # in place
        x = dpnp.arange(10)
        rng.permuted(x, out=x)
        assert_array_equal(numpy.sort(dpnp.asnumpy(x)), numpy.arange(10))

        # out may be a usm_ndarray
        out = dpnp.get_usm_ndarray(dpnp.empty(10, dtype=x.dtype))
        assert rng.permuted(x, out=out) is out
        assert_array_equal(numpy.sort(dpnp.asnumpy(out)), numpy.arange(10))

        res = rng.permuted([[1, 2], [3, 4]], axis=0)
        assert isinstance(res, dpnp.ndarray)


class TestChoice:
    def test_int(self):
        rng = default_rng(16)
        res = rng.choice(5, size=1000)
        assert res.dtype == dpnp.int64
        assert_array_equal(numpy.unique(dpnp.asnumpy(res)), numpy.arange(5))

        res = rng.choice(5)
        assert isinstance(res, dpnp.ndarray) and res.shape == ()
        assert rng.choice(5, size=()).shape == ()
        assert rng.choice(0, size=0).shape == (0,)
        assert rng.choice(5, size=(2, 3)).shape == (2, 3)

    def test_without_replacement(self):
        rng = default_rng(17)
        res = dpnp.asnumpy(rng.choice(100, size=(10, 10), replace=False))
        assert_array_equal(numpy.sort(res, axis=None), numpy.arange(100))
        res = dpnp.asnumpy(rng.choice(1000, size=5, replace=False))
        assert len(numpy.unique(res)) == 5

    def test_weighted(self):
        n = 10**5
        p = numpy.array([0.1, 0.0, 0.3, 0.6])
        rng = default_rng(18)
        for pp in (p, dpnp.asarray(p)):
            res = dpnp.asnumpy(rng.choice(4, size=n, p=pp))
            freq = numpy.bincount(res, minlength=4) / n
            assert (abs(freq - p) <= 5 * numpy.sqrt(p * (1 - p) / n)).all()

    @pytest.mark.parametrize("replace", [True, False])
    def test_complex_device_p(self, replace):
        p = dpnp.asarray([0.5, 0.5 + 1j], dtype=dpnp.complex64)
        with assert_raises_regex(TypeError, "Cannot cast"):
            default_rng(0).choice(2, p=p, replace=replace)

    @pytest.mark.skipif(
        not has_support_aspect64(), reason="fp64 is required for the CDF"
    )
    def test_weighted_float32_small_p(self):
        # a float32 CDF and uniform reach only 1 in 6 of the small categories
        m = 2**20
        p = dpnp.full(m + 1, 0.01 / m, dtype=dpnp.float32)
        p[0] = 0.99
        res = default_rng(21).choice(m + 1, size=2 * 10**6, p=p)
        res = dpnp.asnumpy(res)
        small = res[res > 0]
        repeats = small.size - numpy.unique(small).size
        # the expected number of pairs of equal draws
        expected = small.size**2 / (2 * m)
        assert abs(repeats - expected) <= 5 * numpy.sqrt(expected) + 5

    def test_small_sample_without_replacement(self, monkeypatch):
        # a few values of a large population are drawn without permuting it
        def _permuted(*args, **kwargs):
            raise AssertionError("the population was permuted")

        monkeypatch.setattr(Generator, "_permutation_index", _permuted)
        rng = default_rng(19)
        res = dpnp.asnumpy(rng.choice(10**9, 10, replace=False))
        assert numpy.unique(res).size == 10
        assert ((res >= 0) & (res < 10**9)).all()

        # and every value is as likely
        pop, n, calls = 10**4, 25, 400
        draws = [
            dpnp.asnumpy(rng.choice(pop, n, replace=False))
            for _ in range(calls)
        ]
        assert all(numpy.unique(d).size == n for d in draws)
        counts = numpy.bincount(numpy.concatenate(draws) // 1000, minlength=10)
        expected = n * calls / 10
        assert (abs(counts - expected) <= 5 * numpy.sqrt(expected * 0.9)).all()

    def test_small_sample_repeating_draws(self, monkeypatch):
        # draws that keep repeating fall back to a permutation
        rng = default_rng(20)
        monkeypatch.setattr(
            Generator,
            "integers",
            lambda self, low, high, size, usm_type: dpnp.zeros(
                size, dtype=dpnp.int64
            ),
        )
        res = dpnp.asnumpy(rng.choice(10**4, 10, replace=False))
        assert numpy.unique(res).size == 10

    def test_weighted_without_replacement_tiny_p(self):
        # E / p overflowed to the inf of the zero p, which then tied with it
        ft = dpnp.default_float_type()
        tiny = 10 * float(numpy.finfo(ft).smallest_subnormal)
        p = numpy.array([0.0, 1.0, tiny])
        for seed in range(20):
            res = default_rng(seed).choice(3, size=2, replace=False, p=p)
            assert sorted(dpnp.asnumpy(res)) == [1, 2]

    def test_weighted_without_replacement_p_below_float32(
        self, discrete_precision
    ):
        # a host p below the float32 range was 0 there, tied with the zero p
        p = numpy.array([0.0, 1.0, 1e-100])
        for seed in range(20):
            res = default_rng(seed).choice(3, size=2, replace=False, p=p)
            assert sorted(dpnp.asnumpy(res)) == [1, 2]

    def test_weighted_without_replacement(self):
        # every call waits for the device, which is slow on a CPU device
        n = 2000
        p = numpy.array([0.1, 0.0, 0.3, 0.6])
        rng = default_rng(19)
        res = numpy.array(
            [
                dpnp.asnumpy(rng.choice(4, size=2, replace=False, p=p))
                for _ in range(n)
            ]
        )
        assert (res != 1).all()
        assert (res[:, 0] != res[:, 1]).all()

        # the first draw is from p, and the second from p conditioned on
        # not being the first
        freq = numpy.bincount(res[:, 0], minlength=4) / n
        assert (abs(freq - p) <= 5 * numpy.sqrt(p * (1 - p) / n)).all()
        pair = (res[:, 0] == 3) & (res[:, 1] == 2)
        prob = 0.6 * 0.3 / 0.4
        assert abs(pair.mean() - prob) <= 5 * numpy.sqrt(prob * (1 - prob) / n)

    def test_array(self):
        rng = default_rng(20)
        a = dpnp.asarray([10, 20, 30])
        res = rng.choice(a, size=100)
        assert set(dpnp.asnumpy(res)) <= {10, 20, 30}
        res = rng.choice(a)
        assert res.shape == ()

        a = numpy.arange(12).reshape(3, 4)
        res = dpnp.asnumpy(rng.choice(a, size=5))
        assert res.shape == (5, 4)
        assert (res[:, 1:] - res[:, :1] == [1, 2, 3]).all()
        res = dpnp.asnumpy(rng.choice(a, size=(2, 2), axis=1, replace=False))
        assert res.shape == (3, 2, 2)
        assert_array_equal(numpy.sort(res[0], axis=None), a[0])
        assert rng.choice(a, axis=1).shape == (3,)


@pytest.mark.skipif(len(_all_devices()) < 2, reason="needs two devices")
class TestDeviceIndependence:
    def _draw(self, device, bitgen):
        rng = Generator(bitgen(12, device=device))
        return (
            rng.random(1000, dtype=dpnp.float32),
            rng.integers(0, 1000, size=1000),
            rng.bit_generator.random_raw(1000),
            rng.normal(size=1000, dtype=dpnp.float32),
            rng.gamma(0.7, size=1000, dtype=dpnp.float32),
            rng.poisson([3.0, 50.0], size=(500, 2)),
            rng.binomial(100, 0.3, size=1000),
            rng.zipf(2.0, size=1000),
            rng.hypergeometric(50, 70, 30, size=1000),
        )

    @pytest.mark.parametrize("bitgen", [Philox4x3210, PCG64DXSM, MRG32k3a])
    def test_same_values(self, bitgen):
        devices = _all_devices()
        ref = [dpnp.asnumpy(x) for x in self._draw(devices[0], bitgen)]
        for dev in devices[1:]:
            res = [dpnp.asnumpy(x) for x in self._draw(dev, bitgen)]
            # uniform bits and integers are exact
            for a, b in zip(ref[:3], res[:3]):
                assert_array_equal(a, b)
            # transcendental functions may differ in the last bits
            for a, b in zip(ref[3:5], res[3:5]):
                assert_allclose(a, b, rtol=1e-4, atol=1e-5)
            # and so may flip a rejection test, which shifts the rest of
            # the work-item's stream; the discrete samplers compute in
            # float32 without fp64, so their values differ from fp64 devices
            if dev.has_aspect_fp64 == devices[0].has_aspect_fp64:
                for a, b in zip(ref[5:], res[5:]):
                    assert (a != b).mean() < 0.05
