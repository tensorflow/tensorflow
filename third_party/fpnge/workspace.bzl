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
# =============================================================================

"""Point to the fpnge repo on GitHub."""

load("//third_party:repo.bzl", "tf_http_archive", "tf_mirror_urls")

def repo():
    FPNGE_COMMIT = "731e17d30e48f6cf0661e481dd5e519a775d5ab1"
    tf_http_archive(
        name = "fpnge",
        strip_prefix = "fpnge-" + FPNGE_COMMIT,
        sha256 = "369e84b3148ba0218b07a726f251ecc9af7596ccbff5d69760fa64b177c651b0",
        urls = tf_mirror_urls("https://github.com/veluca93/fpnge/archive/" + FPNGE_COMMIT + ".tar.gz"),
        build_file = "//third_party/fpnge:fpnge.BUILD.bazel",
    )
