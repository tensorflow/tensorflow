#!/usr/bin/env python3
# Copyright 2025 The OpenXLA Authors.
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
"""Bazel credential helper for the rocm_rbe_internal RBE backend.

Implements the Bazel/EngFlow credential helper protocol
(https://github.com/EngFlow/credential-helper-spec/blob/main/spec.md):
Bazel invokes `<this> get`, feeding `{"uri": "..."}` on stdin, and expects
`{"headers": {"Authorization": ["Bearer <token>"]}}` on stdout (or `{}` when
the request URI is not an allowlisted HTTPS Buildbarn endpoint).

Instead of the mTLS client certs used by rocm_rbe_dev, this backend
authenticates to the Buildbarn cluster at bb-rbe.amd.com with a 3h-lived
JWS bearer token minted by an internal token service. Both the Buildbarn
cluster and the token service are only reachable from the AMD internal
network -- this helper, and the rocm_rbe_internal config it backs, do not
work outside of it. The token service does not require any authentication
of its own, since network reachability is the only gate. Bazel caches the
headers this helper returns for 30 min by default (comfortably inside the
token's 3h validity, so rocm_xla.bazelrc doesn't override it), or per the
"expires" field in the token response when present, rather than calling
this helper on every request. The token endpoint is overridable via
BB_RBE_TOKEN_URL (restricted to HTTPS on token.bb-rbe.amd.com).
"""

import datetime
import json
import os
import re
import sys
from typing import Any, Dict, Mapping, Optional, Sequence, TextIO
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_TOKEN_URL = "https://token.bb-rbe.amd.com/token"
ALLOWED_TOKEN_HOSTS = frozenset({"token.bb-rbe.amd.com"})
ALLOWED_TARGET_HOSTS = frozenset({
    "cas.bb-rbe.amd.com",
    "exec.bb-rbe.amd.com",
    "bes.bb-rbe.amd.com",
})
MAX_REQUEST_BYTES = 64 * 1024
MAX_RESPONSE_BYTES = 64 * 1024
REQUEST_TIMEOUT_SECONDS = 10

_RFC3339_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[Tt](\d{2}:\d{2}:\d{2})(?:\.\d+)?([Zz]|[+-]\d{2}:\d{2})$"
)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
  """Rejects HTTP redirects to prevent scheme or host downgrades."""

  def redirect_request(
      self,
      req: urllib.request.Request,
      fp: Any,
      code: int,
      msg: str,
      headers: Any,
      newurl: str,
  ) -> Optional[urllib.request.Request]:
    raise urllib.error.HTTPError(
        req.full_url,
        code,
        f"redirect to {newurl!r} is not allowed",
        headers,
        fp,
    )


def _build_https_opener() -> urllib.request.OpenerDirector:
  """Builds an OpenerDirector allowing only HTTPS requests without redirects."""
  opener = urllib.request.OpenerDirector()
  opener.add_handler(urllib.request.HTTPSHandler())
  opener.add_handler(urllib.request.UnknownHandler())
  opener.add_handler(urllib.request.HTTPDefaultErrorHandler())
  opener.add_handler(_NoRedirectHandler())
  opener.add_handler(urllib.request.HTTPErrorProcessor())
  return opener


def _normalize_rfc3339(value: Any) -> Optional[str]:
  """Normalizes an RFC 3339 timestamp string to UTC `YYYY-MM-DDTHH:MM:SSZ`.

  Bazel's credential helper response parser uses `yyyy-MM-dd'T'HH:mm:ssXXX`
  and rejects fractional seconds, timezone-naive timestamps, and date-only
  strings. Also handles the "Z" suffix and fractional seconds manually so this
  works on older Python 3.8/3.9 dev machines.

  Args:
    value: Candidate `expires` field value from the token service JSON.

  Returns:
    Normalized UTC RFC 3339 timestamp string without fractional seconds, or
    None if `value` is not a valid timezone-aware RFC 3339 timestamp string.
  """
  if not isinstance(value, str):
    return None
  match = _RFC3339_RE.fullmatch(value)
  if match is None:
    return None
  date_part, time_part, tz_part = match.groups()
  normalized_tz = "+00:00" if tz_part.upper() == "Z" else tz_part
  try:
    dt = datetime.datetime.fromisoformat(
        f"{date_part}T{time_part}{normalized_tz}"
    )
  except ValueError:
    return None
  if dt.tzinfo is None:
    return None
  return dt.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_supported_target_uri(uri: Any) -> bool:
  """Returns whether `uri` is an allowlisted HTTPS Buildbarn RBE endpoint.

  Args:
    uri: Target URI string from Bazel's credential helper request.

  Returns:
    True if `uri` uses `https`, has no userinfo, uses the default port (or
    omits it), and targets an allowlisted Buildbarn hostname.
  """
  if not isinstance(uri, str) or not uri:
    return False
  try:
    parsed = urllib.parse.urlsplit(uri)
    port = parsed.port
  except ValueError:
    return False
  return (
      parsed.scheme == "https"
      and parsed.username is None
      and parsed.password is None
      and port in (None, 443)
      and parsed.hostname in ALLOWED_TARGET_HOSTS
  )


def _validate_token_url(token_url: str) -> str:
  """Validates that `token_url` is an HTTPS URL on an allowed token host.

  Args:
    token_url: Token endpoint URL string.

  Returns:
    The validated `token_url` string.

  Raises:
    ValueError: If `token_url` is not an HTTPS URL targeting an allowlisted
      token hostname without userinfo.
  """
  parsed = urllib.parse.urlsplit(token_url)
  port = parsed.port
  if (
      parsed.scheme != "https"
      or parsed.username is not None
      or parsed.password is not None
      or parsed.hostname not in ALLOWED_TOKEN_HOSTS
      or (port is not None and port <= 0)
  ):
    raise ValueError(
        f"unsupported token URL {token_url!r}: must be https on"
        f" {sorted(ALLOWED_TOKEN_HOSTS)}"
    )
  return token_url


def _read_request_uri(
    stdin: TextIO,
    max_bytes: int = MAX_REQUEST_BYTES,
) -> str:
  """Reads and validates the JSON credential request from stdin.

  Args:
    stdin: Input stream containing the JSON request `{"uri": "..."}`.
    max_bytes: Maximum allowed request size in characters.

  Returns:
    The requested URI string.

  Raises:
    ValueError: If the request exceeds `max_bytes`, is malformed JSON, is not a
      JSON object, or lacks a string `"uri"` field.
  """
  raw = stdin.read(max_bytes + 1)
  if len(raw) > max_bytes:
    raise ValueError(f"credential request exceeds {max_bytes} characters")
  payload = json.loads(raw)
  if not isinstance(payload, dict):
    raise ValueError("credential request must be a JSON object")
  uri = payload.get("uri")
  if not isinstance(uri, str):
    raise ValueError("credential request missing string 'uri' field")
  return uri


def fetch_token_payload(
    token_url: str,
    opener: Optional[urllib.request.OpenerDirector] = None,
    timeout: float = REQUEST_TIMEOUT_SECONDS,
    max_bytes: int = MAX_RESPONSE_BYTES,
) -> Dict[str, Any]:
  """Fetches and parses the JSON payload from the token service.

  Args:
    token_url: Token service endpoint URL.
    opener: Optional custom OpenerDirector; defaults to an HTTPS-only opener
      with redirects disabled.
    timeout: Network request timeout in seconds.
    max_bytes: Maximum allowed response body size in bytes.

  Returns:
    Parsed JSON dictionary returned by the token service.

  Raises:
    ValueError: If `token_url` is invalid, the response exceeds `max_bytes`,
      the body is not valid UTF-8, or the JSON payload is not an object.
    urllib.error.URLError: If the HTTP request fails.
    json.JSONDecodeError: If the response body is not valid JSON.
  """
  validated_url = _validate_token_url(token_url)
  active_opener = opener if opener is not None else _build_https_opener()
  with active_opener.open(validated_url, timeout=timeout) as resp:
    raw = resp.read(max_bytes + 1)
  if len(raw) > max_bytes:
    raise ValueError(
        f"token response from {validated_url} exceeds {max_bytes} bytes"
    )
  text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
  data = json.loads(text)
  if not isinstance(data, dict):
    raise ValueError(
        f"expected JSON object from {validated_url}, got {type(data).__name__}"
    )
  return data


def build_credentials_response(
    data: Mapping[str, Any],
    token_url: str,
    stderr: TextIO = sys.stderr,
) -> Dict[str, Any]:
  """Builds a Bazel credential helper response from a token service payload.

  Args:
    data: Parsed JSON object from the token service.
    token_url: Token service URL for diagnostic error messages.
    stderr: Stream where warning/error messages are written.

  Returns:
    Credential helper response dict (`{"headers": ..., "expires": ...}`).

  Raises:
    ValueError: If `data` does not contain a valid bearer token string.
  """
  token = data.get("token")
  if not isinstance(token, str) or not token or "\r" in token or "\n" in token:
    raise ValueError(f"no valid token in response from {token_url}")

  out: Dict[str, Any] = {"headers": {"Authorization": [f"Bearer {token}"]}}
  expires = data.get("expires")
  if expires is not None and (not isinstance(expires, str) or expires):
    normalized_expires = _normalize_rfc3339(expires)
    if normalized_expires is not None:
      out["expires"] = normalized_expires
    else:
      # Bazel requires "expires" to be RFC 3339 without fractional seconds;
      # fall back to Bazel's default cache duration instead of failing the
      # build when the token itself is valid.
      stderr.write(
          "bb_rbe_credential_helper: ignoring non-RFC-3339 'expires' value"
          f" from {token_url}: {expires!r}\n"
      )
  return out


def get_credentials(
    argv: Sequence[str],
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
    environ: Mapping[str, str] = os.environ,
    opener: Optional[urllib.request.OpenerDirector] = None,
) -> int:
  """Handles a Bazel credential helper invocation.

  Args:
    argv: Command-line arguments (expects `argv[1] == "get"`).
    stdin: Input stream providing the JSON request.
    stdout: Output stream receiving the JSON credential response.
    stderr: Error stream for diagnostics.
    environ: Process environment mapping used to look up `BB_RBE_TOKEN_URL`.
    opener: Optional OpenerDirector override for testing.

  Returns:
    Process exit code (0 on success, 1 on error).
  """
  if len(argv) != 2 or argv[1] != "get":
    stderr.write("usage: bb_rbe_credential_helper.py get\n")
    return 1

  try:
    uri = _read_request_uri(stdin)
  except (ValueError, json.JSONDecodeError) as e:
    stderr.write(f"bb_rbe_credential_helper: invalid request: {e}\n")
    return 1

  if not _is_supported_target_uri(uri):
    json.dump({}, stdout)
    return 0

  token_url = environ.get("BB_RBE_TOKEN_URL", DEFAULT_TOKEN_URL)
  try:
    data = fetch_token_payload(token_url, opener=opener)
    out = build_credentials_response(data, token_url, stderr=stderr)
  except (
      urllib.error.URLError,
      json.JSONDecodeError,
      UnicodeDecodeError,
      ValueError,
      TimeoutError,
      OSError,
  ) as e:
    stderr.write(
        "bb_rbe_credential_helper: failed to fetch token from"
        f" {token_url}: {e}\n"
    )
    return 1

  json.dump(out, stdout)
  return 0


def main() -> int:
  """Entry point for the Bazel credential helper CLI."""
  return get_credentials(
      sys.argv,
      sys.stdin,
      sys.stdout,
      sys.stderr,
      environ=os.environ,
  )


if __name__ == "__main__":
  sys.exit(main())
