# *****************************************************************************
# Copyright (c) 2026, Intel Corporation
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# - Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# - Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# - Neither the name of the copyright holder nor the names of its contributors
#   may be used to endorse or promote products derived from this software
#   without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
# THE POSSIBILITY OF SUCH DAMAGE.
# *****************************************************************************

"""scikit-build-core version provider for ``TAG[+DISTANCE.gHASH[.dirty]]``

The version versioneer computed: setuptools-scm's default scheme fails on a
commit after an ``X.Y.ZdevN`` tag with N > 0, which dpnp makes every cycle.
"""


def _version_scheme(version):
    return version.format_with("{tag}")


def _local_scheme(version):
    if version.exact:
        return ""
    return version.format_choice(
        "+{distance}.{node}", "+{distance}.{node}.dirty"
    )


def dynamic_metadata(settings, project):
    from setuptools_scm import get_version

    return {
        "version": get_version(
            version_scheme=_version_scheme,
            local_scheme=_local_scheme,
            # versioneer's version of a tree without git metadata
            fallback_version="0+unknown",
            dist_name=project["name"],
        )
    }


def get_requires_for_dynamic_metadata(settings):
    return ["setuptools-scm>=8"]
