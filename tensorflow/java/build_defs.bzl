# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Compatibility exports for the legacy Java client."""

load(
    "//tensorflow:java_opts.bzl",
    _EP_DISABLED_CHECKS = "EP_DISABLED_CHECKS",
    _EP_ENABLED_WARNINGS = "EP_ENABLED_WARNINGS",
    _EP_OPTS = "EP_OPTS",
    _JAVACOPTS = "JAVACOPTS",
    _JAVA_VERSION_OPTS = "JAVA_VERSION_OPTS",
)

EP_DISABLED_CHECKS = _EP_DISABLED_CHECKS
EP_ENABLED_WARNINGS = _EP_ENABLED_WARNINGS
EP_OPTS = _EP_OPTS
JAVACOPTS = _JAVACOPTS
JAVA_VERSION_OPTS = _JAVA_VERSION_OPTS
