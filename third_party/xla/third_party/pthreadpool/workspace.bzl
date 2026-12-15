# Copyright 2026 The OpenXLA Authors. All Rights Reserved.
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
# =============================================================================

"""pthreadpool is a portable and efficient thread pool implementation."""

load("//third_party:repo.bzl", "tf_http_archive", "tf_mirror_urls")

def repo():
    tf_http_archive(
        name = "pthreadpool",
        sha256 = "6b6b7b72541624fc11b063dd549ed4cd55af63ca0af4945315a9097891280172",
        strip_prefix = "pthreadpool-29d52fac2d329118e0223a9348c5ca761bceda5e",
        urls = tf_mirror_urls("https://github.com/google/pthreadpool/archive/29d52fac2d329118e0223a9348c5ca761bceda5e.zip"),
    )
