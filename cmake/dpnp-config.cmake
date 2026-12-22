#.rst:
#
# Find the include directory for ``dpnp4pybind11.hpp`` and dpnp tensor kernels.
#
# This module sets the following variables:
#
# ``Dpnp_FOUND``
#   True if DPNP was found.
# ``Dpnp_INCLUDE_DIR``
#   The include directory needed to use dpnp.
# ``Dpnp_TENSOR_INCLUDE_DIR``
#   The include directory for tensor kernels implementation.
# ``Dpnp_VERSION``
#   The version of dpnp found.
#
# The module will also explicitly define two cache variables:
#
# ``Dpnp_INCLUDE_DIR``
# ``Dpnp_TENSOR_INCLUDE_DIR``
#
# The package directory is located relative to this file when it is installed
# in ``<site-packages>/dpnp/cmake`` or ``<prefix>/lib/cmake/dpnp``. Otherwise
# it is queried from ``python -m dpnp``.
#

set(_dpnp_pkg_dir)
if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/../include/dpnp4pybind11.hpp")
    # <site-packages>/dpnp/cmake
    get_filename_component(_dpnp_pkg_dir "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
else()
    # <prefix>/lib/cmake/dpnp, with dpnp in <prefix>/lib/python3.X/site-packages
    # (POSIX) or <prefix>/Lib/site-packages (Windows)
    file(
        GLOB _dpnp_pkg_dirs
        LIST_DIRECTORIES true
        "${CMAKE_CURRENT_LIST_DIR}/../../python*/site-packages/dpnp"
        "${CMAKE_CURRENT_LIST_DIR}/../../site-packages/dpnp"
    )
    list(LENGTH _dpnp_pkg_dirs _dpnp_n)
    if(_dpnp_n EQUAL 1 AND EXISTS "${_dpnp_pkg_dirs}/include/dpnp4pybind11.hpp")
        get_filename_component(_dpnp_pkg_dir "${_dpnp_pkg_dirs}" ABSOLUTE)
    endif()
endif()

if(_dpnp_pkg_dir)
    set(_dpnp_include_dir "${_dpnp_pkg_dir}/include")
    set(_dpnp_tensor_include_dir "${_dpnp_pkg_dir}/libtensor/include")
else()
    if(NOT Python_EXECUTABLE)
        find_package(Python 3.11 QUIET COMPONENTS Interpreter)
    endif()
    if(Python_EXECUTABLE)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -m dpnp --include-dir
            OUTPUT_VARIABLE _dpnp_include_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -m dpnp --tensor-include-dir
            OUTPUT_VARIABLE _dpnp_tensor_include_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -c "import dpnp; print(dpnp.__version__)"
            OUTPUT_VARIABLE Dpnp_VERSION
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
    endif()
endif()

find_path(
    Dpnp_INCLUDE_DIR
    dpnp4pybind11.hpp
    HINTS "${_dpnp_include_dir}"
    NO_DEFAULT_PATH
)

find_path(
    Dpnp_TENSOR_INCLUDE_DIR
    kernels
    HINTS "${_dpnp_tensor_include_dir}"
    NO_DEFAULT_PATH
)

set(Dpnp_INCLUDE_DIRS ${Dpnp_INCLUDE_DIR})

# handle the QUIETLY and REQUIRED arguments and set Dpnp_FOUND to TRUE if
# all listed variables are TRUE
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(
    Dpnp
    REQUIRED_VARS Dpnp_INCLUDE_DIR Dpnp_TENSOR_INCLUDE_DIR
    VERSION_VAR Dpnp_VERSION
)

mark_as_advanced(Dpnp_INCLUDE_DIR)
mark_as_advanced(Dpnp_TENSOR_INCLUDE_DIR)
