.. currentmodule:: dpnp.random

Random sampling (:mod:`dpnp.random`)
====================================

.. hint:: `NumPy API Reference: Random sampling <https://numpy.org/doc/stable/reference/random/index.html>`_

DPNP draws random numbers on the SYCL device, by default with the
counter-based Philox4x32x10 generator of the oneMKL device RNG API, or with
NumPy's PCG64DXSM generator or the MRG32k3a generator of the oneMKL device
RNG API. A oneMath build takes Philox4x32x10 and MRG32k3a from oneMath's
device RNG API instead. It provides both NumPy random APIs: the
:class:`Generator` API recommended for new code, and the legacy
:class:`RandomState` API with the module-level functions built on it.

.. code-block:: python

    import dpnp

    rng = dpnp.random.default_rng(seed=42)
    x = rng.standard_normal((3, 4))                # on the default device
    y = rng.integers(0, 10, size=5, usm_type="shared")

    rng = dpnp.random.default_rng(42, device="cpu")

A generator draws all its samples on one SYCL queue, chosen with the
``device`` or ``sycl_queue`` keyword when it is created. All samples are
:class:`dpnp.ndarray`, zero-dimensional when ``size`` is ``None``.

.. _random-differences:

Differences from NumPy
----------------------

* The streams differ from NumPy's, except that :class:`PCG64DXSM` gives
  NumPy's raw values, :meth:`Generator.random`, :meth:`Generator.uniform`
  and :meth:`Generator.bytes`, and can exchange states with
  :class:`numpy.random.PCG64DXSM`. For a given seed, output size and data
  type, the raw bits and the uniform floats are the same on every device.
  The other distributions use transcendental functions, which may round
  differently on another device: their samples agree to a few ULP where
  the formula is well conditioned and more loosely where it isn't, and
  where a rejection sampler takes another candidate on one device, some
  of the later samples differ too. The discrete distributions also depend
  on the device's support of double precision, as noted below.
* The values depend on the output size: a draw is not a prefix of a
  larger one, and two draws of ``n`` values differ from one draw of
  ``2 * n``, but for the methods :class:`PCG64DXSM` draws in the order of
  its stream. Code splitting its draws into chunks gets other values.
* The floating-point distributions take a ``dtype`` keyword, as in CuPy,
  which defaults to the default floating-point type of the device, so on a
  device without double precision the same seed gives other values by
  default.
* All methods take a ``usm_type`` keyword. With ``usm_type=None``, the
  default, the samples take the USM type of the array parameters, or
  ``"device"`` when there are none.
* Parameters on the host (Python scalars, lists and NumPy arrays) are
  checked as in NumPy. In :class:`Generator`, parameters in
  :class:`dpnp.ndarray` are not, since that would wait for the device.
  Invalid ones give undefined values, such as NaN or the smallest ``int64``,
  but the kernels handle them safely: they never loop without end or access
  memory out of bounds. Floating-point arrays given for integer parameters
  are converted as by :meth:`dpnp.ndarray.astype`, whose result for NaN and
  out-of-range values is undefined.
* Parameters given as lists or NumPy arrays are copied to the device first,
  which waits for the work already submitted to the queue. Scalars and
  :class:`dpnp.ndarray` parameters don't wait.
* The discrete distributions return ``int64`` values. They compute in double
  precision on devices supporting it, and in single precision otherwise.
  There, the streams differ from the ones of devices with double precision,
  and the samples of ``poisson`` and ``binomial`` with a standard deviation
  above about ``2**22`` are only multiples of a power of two. Single
  precision also leaves out probabilities below about ``2**-24``, which cuts
  the far tails of ``binomial`` and thins the large values of ``zipf`` for a
  small ``a``, and ``negative_binomial`` with a large ``n`` is slightly
  biased, as single-precision ``gamma`` of a large shape is.
* ``zipf`` follows the Zipf distribution truncated to the largest ``int64``.
  NumPy's rejection test rounds to accepting every sample above ``2**53``,
  which makes its tail too heavy for ``a`` close to 1.
* The integer results of :class:`RandomState` and of the :mod:`dpnp.random`
  functions are ``int64`` by default, such as those of ``randint``,
  ``random_integers``, ``choice``, ``permutation`` of an integer and the
  discrete distributions, :meth:`RandomState.tomaxint` reaches the
  largest ``int64`` and :meth:`RandomState.multinomial` takes an ``int64``
  ``n``. NumPy uses a C ``long`` instead, which is ``int32`` on Windows.
* :meth:`RandomState.hypergeometric` requires ``ngood`` and ``nbad`` below
  ``10**9``, as NumPy's ``Generator`` does.
* ``multivariate_hypergeometric`` requires ``sum(colors)`` below ``10**9``
  for the ``"count"`` method too.
* ``dirichlet`` draws from the logarithms of gamma variates where NumPy
  breaks a stick, for ``alpha`` all below 0.1, so that small components are
  0 only where they underflow, while NumPy's stick rounds many more of its
  later components to 0.
* ``choice`` always returns a sample without replacement in random order,
  so its ``shuffle`` parameter has no effect.
* In :class:`Generator`, ``p`` of ``choice`` and ``pvals`` of
  ``multinomial`` are only checked when they are on the host, as the other
  parameters are.
* :meth:`Generator.shuffle` and :func:`shuffle` only accept an array on the
  device, a :class:`dpnp.ndarray` or :class:`dpnp.tensor.usm_ndarray`, as in
  CuPy.
* Generators and bit generators cannot be pickled or deep-copied,
  and :class:`Philox4x3210` and :class:`MRG32k3a` have no ``advance`` or
  ``jumped`` method.

Random Generator
----------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   default_rng
   Generator

Accessing the bit generator and spawning
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Generator.bit_generator
   Generator.spawn
   Generator.sycl_device
   Generator.sycl_queue

Simple random data
^^^^^^^^^^^^^^^^^^

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Generator.integers
   Generator.random
   Generator.choice
   Generator.bytes

Permutations
^^^^^^^^^^^^

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Generator.shuffle
   Generator.permutation
   Generator.permuted

Distributions
^^^^^^^^^^^^^

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Generator.beta
   Generator.binomial
   Generator.chisquare
   Generator.dirichlet
   Generator.exponential
   Generator.f
   Generator.gamma
   Generator.geometric
   Generator.gumbel
   Generator.hypergeometric
   Generator.laplace
   Generator.logistic
   Generator.lognormal
   Generator.logseries
   Generator.multinomial
   Generator.multivariate_hypergeometric
   Generator.multivariate_normal
   Generator.negative_binomial
   Generator.noncentral_chisquare
   Generator.noncentral_f
   Generator.normal
   Generator.pareto
   Generator.poisson
   Generator.power
   Generator.rayleigh
   Generator.standard_cauchy
   Generator.standard_exponential
   Generator.standard_gamma
   Generator.standard_normal
   Generator.standard_t
   Generator.triangular
   Generator.uniform
   Generator.vonmises
   Generator.wald
   Generator.weibull
   Generator.zipf

Bit generators
--------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BitGenerator
   BitGenerator.lock
   BitGenerator.random_raw
   BitGenerator.seed_seq
   BitGenerator.spawn
   BitGenerator.state
   BitGenerator.sycl_device
   BitGenerator.sycl_queue
   Philox4x3210
   Philox4x3210.state
   PCG64DXSM
   PCG64DXSM.advance
   PCG64DXSM.jumped
   PCG64DXSM.state
   MRG32k3a
   MRG32k3a.state
   SeedSequence

Legacy random generation
------------------------

.. hint:: `NumPy API Reference: Legacy random generation <https://numpy.org/doc/stable/reference/random/legacy.html>`_

:class:`RandomState` keeps the parameter checks of NumPy's legacy one, also
for parameters in :class:`dpnp.ndarray`, as CuPy's does, so that a call with
such parameters waits for the device to check them. The module-level
functions use one :class:`RandomState` per SYCL queue: the
queue given by the ``device`` or ``sycl_queue`` keyword, or else the queue of
a :class:`dpnp.ndarray` parameter, or else the default queue.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   RandomState
   seed
   get_state
   set_state
   get_bit_generator
   set_bit_generator

Simple random data
^^^^^^^^^^^^^^^^^^

.. autosummary::
   :toctree: generated/
   :nosignatures:

   rand
   randn
   randint
   random_integers
   random_sample
   random
   ranf
   sample
   choice
   bytes

Permutations
^^^^^^^^^^^^

.. autosummary::
   :toctree: generated/
   :nosignatures:

   shuffle
   permutation

Distributions
^^^^^^^^^^^^^

.. autosummary::
   :toctree: generated/
   :nosignatures:

   beta
   binomial
   chisquare
   dirichlet
   exponential
   f
   gamma
   geometric
   gumbel
   hypergeometric
   laplace
   logistic
   lognormal
   logseries
   multinomial
   multivariate_normal
   negative_binomial
   noncentral_chisquare
   noncentral_f
   normal
   pareto
   poisson
   power
   rayleigh
   standard_cauchy
   standard_exponential
   standard_gamma
   standard_normal
   standard_t
   triangular
   uniform
   vonmises
   wald
   weibull
   zipf
