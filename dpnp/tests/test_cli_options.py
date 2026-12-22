import os
import shutil
import subprocess
import sys

import pytest

import dpnp


def test_includes():
    res = subprocess.run(
        [sys.executable, "-m", "dpnp", "--includes"],
        capture_output=True,
    )
    assert res.returncode == 0
    assert res.stdout
    flags = res.stdout.decode("utf-8")
    res = subprocess.run(
        [sys.executable, "-m", "dpnp", "--include-dir"],
        capture_output=True,
    )
    assert res.returncode == 0
    assert res.stdout
    include_dir = res.stdout.decode("utf-8")
    assert flags == "-I " + include_dir
    # also the header Cython generates, which dpnp4pybind11.hpp includes
    include_dir = include_dir.strip()
    assert os.path.isfile(os.path.join(include_dir, "dpnp4pybind11.hpp"))
    assert os.path.isfile(
        os.path.join(include_dir, "dpnp", "tensor", "_usmarray.h")
    )


def test_tensor_includes():
    res = subprocess.run(
        [sys.executable, "-m", "dpnp", "--tensor-includes"],
        capture_output=True,
    )
    assert res.returncode == 0
    assert res.stdout
    flags = res.stdout.decode("utf-8")
    res = subprocess.run(
        [sys.executable, "-m", "dpnp", "--tensor-include-dir"],
        capture_output=True,
    )
    assert res.returncode == 0
    assert res.stdout
    dir = res.stdout.decode("utf-8")
    assert flags == "-I " + dir
    assert os.path.isdir(os.path.join(dir.strip(), "kernels"))


def test_get_include():
    res = subprocess.run(
        [sys.executable, "-m", "dpnp", "--tensor-include-dir"],
        capture_output=True,
    )
    assert res.returncode == 0
    tensor_include_dir = res.stdout.decode("utf-8").strip()
    include_dir = dpnp.get_include()
    assert os.path.realpath(include_dir) == os.path.realpath(tensor_include_dir)
    assert os.path.isdir(os.path.join(include_dir, "kernels"))


def test_cmakedir():
    res = subprocess.run(
        [sys.executable, "-m", "dpnp", "--cmakedir"], capture_output=True
    )
    assert res.returncode == 0
    assert res.stdout
    cmake_dir = res.stdout.decode("utf-8").strip()
    assert os.path.exists(os.path.join(cmake_dir, "dpnp-config.cmake"))
    assert os.path.exists(os.path.join(cmake_dir, "dpnp-config-version.cmake"))


def _cmake_find_dpnp(tmp_path, prefix, version):
    script = tmp_path / "find_dpnp.cmake"
    script.write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        f"find_package(Dpnp {version} QUIET)\n"
        'message("Dpnp_FOUND=${Dpnp_FOUND}")\n'
        'message("Dpnp_DIR=${Dpnp_DIR}")\n'
        'message("Dpnp_VERSION=${Dpnp_VERSION}")\n'
        'message("Dpnp_INCLUDE_DIR=${Dpnp_INCLUDE_DIR}")\n'
        'message("Dpnp_TENSOR_INCLUDE_DIR=${Dpnp_TENSOR_INCLUDE_DIR}")\n'
    )
    # only the given prefix: no Dpnp_ROOT, no Dpnp_DIR or CMAKE_PREFIX_PATH from
    # the environment, not the environment's prefix found through PATH
    res = subprocess.run(
        [
            "cmake",
            f"-DCMAKE_PREFIX_PATH={prefix}",
            "-DCMAKE_FIND_USE_PACKAGE_ROOT_PATH=OFF",
            "-DCMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH=OFF",
            "-DCMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH=OFF",
            "-DCMAKE_FIND_USE_CMAKE_SYSTEM_PATH=OFF",
            "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF",
            "-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF",
            "-P",
            str(script),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    # message() without a mode prints to stderr
    return dict(
        line.split("=", 1) for line in res.stderr.splitlines() if "=" in line
    )


@pytest.mark.skipif(shutil.which("cmake") is None, reason="no cmake")
def test_cmake_find_package(tmp_path):
    res = subprocess.run(
        [sys.executable, "-m", "dpnp", "--cmakedir"], capture_output=True
    )
    assert res.returncode == 0
    cmake_dir = res.stdout.decode("utf-8").strip()
    # site-packages as the only prefix, as scikit-build-core sets it
    prefix = os.path.dirname(os.path.dirname(cmake_dir))

    major, minor = (int(x) for x in dpnp.__version__.split(".")[:2])
    found = _cmake_find_dpnp(tmp_path, prefix, f"{major}.{minor}")
    assert found["Dpnp_FOUND"] == "1"
    assert os.path.samefile(found["Dpnp_DIR"], cmake_dir)
    assert found["Dpnp_VERSION"] == dpnp.__version__
    res = subprocess.run(
        [sys.executable, "-m", "dpnp", "--include-dir"], capture_output=True
    )
    assert res.returncode == 0
    include_dir = res.stdout.decode("utf-8").strip()
    assert os.path.samefile(found["Dpnp_INCLUDE_DIR"], include_dir)
    assert os.path.samefile(
        found["Dpnp_TENSOR_INCLUDE_DIR"], dpnp.get_include()
    )

    # a newer version than the installed one is rejected
    found = _cmake_find_dpnp(tmp_path, prefix, f"{major}.{minor + 1}")
    assert found["Dpnp_FOUND"] != "1"

    # nothing else is searched: with an empty prefix dpnp is not found
    empty = tmp_path / "empty"
    empty.mkdir()
    found = _cmake_find_dpnp(tmp_path, empty, f"{major}.{minor}")
    assert found["Dpnp_FOUND"] != "1"
