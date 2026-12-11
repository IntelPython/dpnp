"""oneMKL VM calls in the VM extension must release the GIL.

On a CPU device oneMKL VM waits on the dependent events and computes on the
calling thread, so a VM call holding the GIL would stop every other Python
thread, dpctl's deferred releases included, until it returns.
"""

import threading
import time

import dpctl
import pytest

import dpnp
import dpnp.libtensor._vm_impl as vmi


def _cpu_device_with_fp64():
    for dev in dpctl.get_devices(device_type="cpu"):
        if dev.has_aspect_fp64:
            return dev
    return None


@pytest.mark.skipif(not vmi._is_available(), reason="requires oneMKL VM")
@pytest.mark.skipif(
    _cpu_device_with_fp64() is None,
    reason="requires a CPU device with fp64 support",
)
def test_vm_call_lets_other_threads_run():
    q = dpctl.SyclQueue(_cpu_device_with_fp64(), property="in_order")
    x = dpnp.linspace(0.0, 100.0, 2**24, sycl_queue=q)
    out = dpnp.empty_like(x)
    if not vmi._mkl_sin_to_call(q, x.get_array(), out.get_array()):
        pytest.skip("oneMKL VM is not used for sin")
    dpnp.sin(x, out=out)
    q.wait()

    ticks = []
    stop = threading.Event()

    def _tick():
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.001)

    th = threading.Thread(target=_tick)
    th.start()
    calls = []
    try:
        for _ in range(20):
            t0 = time.perf_counter()
            dpnp.sin(x, out=out)
            calls.append((t0, time.perf_counter()))
        q.wait()
    finally:
        stop.set()
        th.join()

    call_ms = sum(t1 - t0 for t0, t1 in calls) * 1e3
    if call_ms < 2 * len(calls):
        pytest.skip("the VM calls are too short to observe another thread")
    # a thread waiting for the GIL ticks at most once per call, one that can
    # run while VM computes about once per millisecond
    inside = sum(t0 < t < t1 for t0, t1 in calls for t in ticks)
    assert inside >= 0.3 * call_ms, (
        "another Python thread could not run during oneMKL VM calls: "
        "a VM call holds the GIL (it needs py::gil_scoped_release); "
        f"{inside} ticks in {call_ms:.1f} ms of VM calls"
    )
