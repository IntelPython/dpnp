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

"""Run towncrier with the fragments of each PR in the order of their numbers.

Use it as ``towncrier``, e.g. ``python scripts/towncrier_build.py build
--draft --version dev``.
"""

import inspect
import os
import re
import sys
import types

import towncrier._builder
from towncrier._shell import cli


def _natural_key(name):
    # "3245.fixed.md" sorts as "3245.fixed.0.md", before "3245.fixed.1.md"
    name = re.sub(r"^(\d+\.[a-z]+)\.md$", r"\1.0.md", name)
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name)]


# towncrier keeps the entries of one PR in os.listdir() order
if "files = os.listdir(section_dir)\n" not in inspect.getsource(
    towncrier._builder.find_fragments
):
    raise RuntimeError("towncrier changed how it lists fragments")

_os = types.ModuleType("os")
_os.__dict__.update(os.__dict__)
_os.listdir = lambda path=".": sorted(os.listdir(path), key=_natural_key)
towncrier._builder.os = _os

if __name__ == "__main__":
    sys.exit(cli())
