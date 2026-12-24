# Review instructions for dpnp

"Breaking" means: a result, dtype, shape, exception or placement that differs from NumPy/SciPy or
from the previous release without a deprecation, or code that fails on a device without fp64.

Read the root `AGENTS.md` and the `AGENTS.md` of each folder above a changed file: their rules apply too
and are not repeated here.

## Severity in this repository
- **Critical**: wrong numbers or a data race (missing event dependency, read-after-write on aliased
  src/dst, temporary freed while a kernel uses it); abort, GPU page fault, hang or segfault on a
  supported device; out-of-bounds or int32 index overflow in a kernel; an ABI change in
  `dpnp/include/` or the `_usmarray` public C-API without notice.
- **High**: silent divergence from NumPy/SciPy (accepts what they reject, drops the imaginary part,
  wrong result dtype); code or tests that fail on a device without fp64; missing input validation or
  overlap check in a binding; results placed on the wrong queue or USM type; a bug fix whose test
  passes on master; a CI change that leaves required checks unreported; a packaging floor dropped.
- **Medium**: measurable performance regression (new host sync, full-size temporary, extra kernels
  or host tasks per call); a test that cannot reach the code it claims to cover; a docstring,
  example or changelog fragment that is false or claims more than changed; lost coverage of error paths.
- **Low (nit)**: wording, naming, include order, duplicated helpers, comment length. Prefix with
  "Nit:". At most 3 low findings per review.

## Always check
1. Flag any change that makes work asynchronous (removes a `.wait()`, turns a blocking copy or fill
   into a submitted one) unless every consumer is ordered after it: kernels through
   `depends=_manager.submitted_events`, USM copies, host reads, and views handed to another queue
   by `to_device`, `from_dlpack` or `out=`. Name the consumer that can see stale data.
2. Flag a kernel that writes before it has finished reading its input when src and dst, or an
   output and a flag/temporary buffer, can be the same array: `check_no_overlap` passes identical
   arrays on purpose (fine for elementwise, wrong for select/partition/median-style kernels).
3. Flag validation placed after an early return or fast path (`dst_nelems == 0`, scalar shortcut,
   out-of-range Python int). Errors must come from the function the user called.
   Bad: `dpnp.less(a, 2**70, casting="no")` raising about `less_equal`.
4. Flag double literals or casts inside kernels, and intermediates rounded to float32 before they
   are combined on devices without fp64 (e.g. the midpoint of two int64 values).
5. A bug fix's test must fail on master: flag one that only asserts what master already did (the
   same exception, the same value). Flag tests whose parameters never reach the changed branch:
   arrays below the vectorized or multi-group threshold, missing work-group size classes (e.g.
   513..1024, 4097..8192), `k` values that skip the re-sort path, NaN never in the selected part.
   Flag expected values computed from the result under test, and float16 tolerances that pass an
   off-by-one rank.
6. Flag behaviour that diverges from NumPy (or SciPy for `dpnp.scipy`) on rejected inputs: `"False"`
   or an empty array as a boolean flag, complex into a real parameter, a negative dimension. State
   NumPy's or SciPy's exception and message. Array subscripts are not flags: `a[True]` and `a[[]]`
   are valid NumPy indexing.
7. Flag new full-size temporaries (`broadcast_to` + `ascontiguousarray`, `arange(a.size)`, a second
   `.copy()`), `dpt.asnumpy` of a flag, and extra host tasks or kernel launches per call.
8. Flag tuning thresholds (GPU vs CPU cut-offs, batch sizes) measured on Intel Xe and applied to
   every device with `is_gpu`, including CUDA/HIP.
9. Flag a changelog fragment (`changelog.d/<PR>.<type>.md`) that claims more than the diff fixes, reads
   as the opposite behaviour, mixes a `fixed` and a `changed` item or carries another PR's number, and an
   unreleased change written into `CHANGELOG.md` itself, which only a release edits.
   Entries name public functions: map a changed binding (`_cumsum_1d`, `_gesv`) to the dpnp
   functions that call it (`repeat`, `solve`, `inv`) before calling the entry a mismatch.
10. Flag a docstring claim or `>>>` example the change makes false (a statement that the input is
    modified, an example that now raises or prints a different value).
11. Read every changed build and packaging file (`CMakeLists.txt`, `conda-recipe/*`, `environments/*`,
    `*.tpp`) and every file a commit title names; a dependency removal or lifetime fix usually
    leaves its leftovers or its real change there.

## Do not report
- Anything `.pre-commit-config.yaml` enforces, including workflow syntax and expression contexts
  (actionlint), shell (shellcheck), security lint (bandit) and secrets (gitleaks).
- Changes to generated or vendored files: `dpnp/_version.py` (versioneer) and
  `dpnp/tensor/include/dlpack/*` (DLPack header and its licence).
- Missing ASV benchmarks for a new function: maintainers take those as follow-ups.
- Pre-existing problems outside the diff, unless the diff makes them reachable; then report it
  once, graded by its real impact (a newly reachable data race is still critical).
- The same root cause, or the same unrelated edit, at each site: report it once, at the shared
  helper, and not at all when it was already raised on the PR, marked out of scope or a follow-up,
  or the author already fixed it.
- Failure paths reachable only when a small host allocation (`std::bad_alloc` of a holder tuple)
  or a marker-kernel submission fails, unless you show a concrete wrong result, leak or crash; then
  report it at its real impact, whether or not a code comment documents the behaviour.
- `[build-system]` requiring the released dpctl while `[project]` requires the dev series: the
  split is deliberate (`.github/AGENTS.md`). On a dpctl bump, check every pin that file lists moved.

## Evidence bar
- Cite file:line for every behavioural claim; for numerical claims name the input, dtype and
  device class (GPU, OpenCL CPU, no-fp64 GPU) that fails, and the expected value.
- Do not claim a NumPy/SciPy incompatibility without naming the NumPy/SciPy behaviour and version.
- For a performance claim, name the path that adds the cost (sync, copy, launch); do not guess
  timings.
- A race claim names the producer, the consumer and the missing dependency.
