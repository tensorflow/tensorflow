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
"""Builds one ROCm directory from Spack prefixes.

Spack installs each package in its own prefix. Run this script from Spack
before Bazel. It merges those prefixes into a single tree of symlinks that
looks like a ROCm install. Pass the output to XLA with
--repo_env=ROCM_PATH=<output>.

ROCm prefixes are merged at the root of the output directory. Prefixes listed
in --sysdeps-paths are merged under lib/rocm_sysdeps, which is where ROCm
looks for libraries such as libdrm and libnuma. When --llvm-path is set, llvm,
lib/llvm, and amdgcn are symlinked to it.

Example:
  python3 third_party/gpus/create_rocm_dir_from_spack.py \\
      --output "$PWD/rocm-spack" \\
      --rocm-paths "$TF_ROCM_MULTIPLE_PATHS" \\
      --sysdeps-paths "$TF_ROCM_SYSDEPS_PATHS" \\
      --llvm-path "$LLVM_PATH"
"""

import argparse
import os
import subprocess
import sys


def _split_paths(value):
  """Splits a colon-separated path list.

  Empty entries are dropped and trailing slashes are stripped. "/" becomes
  empty after the strip and is dropped too.
  """
  if not value:
    return []
  paths = (path.strip().rstrip("/") for path in value.split(":"))
  return [path for path in paths if path]


def _merge_prefix(prefix, dest_root, created):
  """Symlinks every regular file under prefix into dest_root.

  Hidden files and directories (for example Spack's .spack/) are skipped.
  Symlinks are followed, and each real file gets its own link, so a lib ->
  lib64 directory symlink is not staged as a single link. Fails if two
  prefixes contain the same relative path.
  """
  if not prefix:
    return
  prefix = os.path.abspath(prefix)
  if not os.path.isdir(prefix):
    raise SystemExit("Not a directory: {}".format(prefix))

  # -L follows symlinks. -type f lists only regular files. An empty prefix
  # prints nothing and exits 0.
  result = subprocess.run(
      ["find", "-L", prefix, "-type", "f"],
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
      universal_newlines=True,
  )
  if result.returncode != 0:
    raise SystemExit(
        "Failed to list {}: {}".format(prefix, result.stderr.strip())
    )

  for file_path in result.stdout.splitlines():
    if not file_path.startswith(prefix):
      raise SystemExit("Unexpected path from find: {}".format(file_path))
    relative_path = file_path[len(prefix) :]
    # Skip hidden files and directories, e.g. Spack's .spack/ metadata.
    if any(part.startswith(".") for part in relative_path.split("/")):
      continue
    link_path = dest_root + relative_path
    if link_path in created:
      raise SystemExit("File already present: {}".format(relative_path))
    parent = os.path.dirname(link_path)
    if parent:
      os.makedirs(parent, exist_ok=True)
    os.symlink(file_path, link_path)
    created[link_path] = True


def _symlink(target, link_path):
  parent = os.path.dirname(link_path)
  if parent:
    os.makedirs(parent, exist_ok=True)
  if os.path.lexists(link_path):
    raise SystemExit("File already present: {}".format(link_path))
  os.symlink(target, link_path)


def _normalize_llvm_path(value):
  """Returns the absolute LLVM path, or "" if none was given."""
  value = value.strip()
  if not value:
    return ""
  stripped = value.rstrip("/")
  if not stripped:
    raise SystemExit("Invalid --llvm-path: {}".format(value))
  llvm_path = os.path.abspath(stripped)
  if not os.path.isdir(llvm_path):
    raise SystemExit("Not a directory: {}".format(llvm_path))
  return llvm_path


def _build(output, rocm_paths, sysdeps_paths, llvm_path):
  if os.path.lexists(output):
    raise SystemExit("Output already exists: {}".format(output))
  # Validate before creating the output so a bad path leaves nothing behind.
  llvm_path = _normalize_llvm_path(llvm_path)
  os.makedirs(output)

  created = {}
  for prefix in rocm_paths:
    _merge_prefix(prefix, output, created)
  if llvm_path:
    _symlink(llvm_path, os.path.join(output, "llvm"))
    _symlink(llvm_path, os.path.join(output, "lib", "llvm"))
    _symlink(os.path.join(llvm_path, "amdgcn"), os.path.join(output, "amdgcn"))
  sysdeps_root = os.path.join(output, "lib", "rocm_sysdeps")
  for prefix in sysdeps_paths:
    _merge_prefix(prefix, sysdeps_root, created)


def main(argv):
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
      "--output",
      required=True,
      help="Directory to create. Must not already exist.",
  )
  parser.add_argument(
      "--rocm-paths",
      default=os.environ.get("TF_ROCM_MULTIPLE_PATHS", ""),
      help=(
          "Colon-separated Spack ROCm prefixes. "
          "Defaults to TF_ROCM_MULTIPLE_PATHS."
      ),
  )
  parser.add_argument(
      "--sysdeps-paths",
      default=os.environ.get("TF_ROCM_SYSDEPS_PATHS", ""),
      help=(
          "Colon-separated prefixes merged under lib/rocm_sysdeps. "
          "Defaults to TF_ROCM_SYSDEPS_PATHS."
      ),
  )
  parser.add_argument(
      "--llvm-path",
      default=os.environ.get("LLVM_PATH", ""),
      help=(
          "LLVM prefix symlinked to llvm, lib/llvm, and amdgcn. "
          "Defaults to LLVM_PATH."
      ),
  )
  parser.add_argument(
      "--quiet", action="store_true", help="Do not print the --repo_env flag."
  )
  args = parser.parse_args(argv[1:])

  rocm_paths = _split_paths(args.rocm_paths)
  if not rocm_paths:
    raise SystemExit(
        "No ROCm prefixes. Pass --rocm-paths or set TF_ROCM_MULTIPLE_PATHS."
    )
  output = os.path.abspath(args.output)
  _build(output, rocm_paths, _split_paths(args.sysdeps_paths), args.llvm_path)

  if not args.quiet:
    print("Created {}".format(output))  # DISABLE_DEBUG_PRINT_CHECK
    print("Pass this to XLA:")  # DISABLE_DEBUG_PRINT_CHECK
    repo_env = "  --repo_env=ROCM_PATH={}".format(output)
    print(repo_env)  # DISABLE_DEBUG_PRINT_CHECK
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv))
