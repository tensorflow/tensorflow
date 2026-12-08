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
"""Unit tests for bb_rbe_credential_helper."""

import email.message
import io
import json
import unittest
import urllib.error
import urllib.request

from build_tools.rocm import bb_rbe_credential_helper as helper


class _FakeResponse:
  """Minimal context-manager response object for opener tests."""

  def __init__(self, body: bytes) -> None:
    self._body = body

  def read(self, size: int = -1) -> bytes:
    if size < 0:
      return self._body
    return self._body[:size]

  def __enter__(self) -> "_FakeResponse":
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    return None


class _FakeOpener(urllib.request.OpenerDirector):
  """Fake OpenerDirector returning a preset response or raising an error."""

  def __init__(self, result: object) -> None:
    super().__init__()
    self._result = result
    self.calls: list[tuple[str, float]] = []

  def open(
      self,
      fullurl,
      data=None,
      timeout=None,
  ):
    del data
    self.calls.append((str(fullurl), float(timeout or 0)))
    if isinstance(self._result, BaseException):
      raise self._result
    assert isinstance(self._result, bytes)
    return _FakeResponse(self._result)


class NormalizeRfc3339Test(unittest.TestCase):

  def test_valid_utc_timestamps(self) -> None:
    self.assertEqual(
        helper._normalize_rfc3339("2025-12-03T10:00:00Z"),
        "2025-12-03T10:00:00Z",
    )
    self.assertEqual(
        helper._normalize_rfc3339("2025-12-03t10:00:00.123456789z"),
        "2025-12-03T10:00:00Z",
    )

  def test_converts_numeric_offset_to_utc(self) -> None:
    self.assertEqual(
        helper._normalize_rfc3339("2025-12-03T12:00:00+02:00"),
        "2025-12-03T10:00:00Z",
    )

  def test_rejects_invalid_and_non_string_values(self) -> None:
    for bad in (
        None,
        1733220000,
        {"ts": "2025-12-03T10:00:00Z"},
        "",
        "2025-12-03",
        "2025-12-03T10:00:00",
        "2025-12-03 10:00:00Z",
        "2025-13-03T10:00:00Z",
        "not-a-timestamp",
    ):
      with self.subTest(bad=bad):
        self.assertIsNone(helper._normalize_rfc3339(bad))


class UriValidationTest(unittest.TestCase):

  def test_supported_target_uris(self) -> None:
    for uri in (
        "https://cas.bb-rbe.amd.com",
        "https://exec.bb-rbe.amd.com/google.devtools.remoteexecution.v2",
        "https://bes.bb-rbe.amd.com:443/build",
        "https://CAS.BB-RBE.AMD.COM/cas",
    ):
      with self.subTest(uri=uri):
        self.assertTrue(helper._is_supported_target_uri(uri))

  def test_rejected_target_uris(self) -> None:
    for uri in (
        "",
        None,
        123,
        "http://cas.bb-rbe.amd.com",
        "grpcs://cas.bb-rbe.amd.com",
        "https://portal.bb-rbe.amd.com",
        "https://token.bb-rbe.amd.com",
        "https://cas.bb-rbe.amd.com.evil.com",
        "https://cas.bb-rbe.amd.com:8443",
        "https://user@cas.bb-rbe.amd.com",
    ):
      with self.subTest(uri=uri):
        self.assertFalse(helper._is_supported_target_uri(uri))

  def test_validate_token_url(self) -> None:
    self.assertEqual(
        helper._validate_token_url("https://token.bb-rbe.amd.com/token"),
        "https://token.bb-rbe.amd.com/token",
    )
    self.assertEqual(
        helper._validate_token_url("https://token.bb-rbe.amd.com:8443/v2"),
        "https://token.bb-rbe.amd.com:8443/v2",
    )
    for bad in (
        "http://token.bb-rbe.amd.com/token",
        "file:///etc/passwd",
        "ftp://token.bb-rbe.amd.com/token",
        "https://evil.example.com/token",
        "https://user@token.bb-rbe.amd.com/token",
        "https://cas.bb-rbe.amd.com/token",
    ):
      with self.subTest(bad=bad):
        with self.assertRaises(ValueError):
          helper._validate_token_url(bad)


class FetchAndResponseTest(unittest.TestCase):

  def test_default_opener_rejects_non_https_and_redirects(self) -> None:
    opener = helper._build_https_opener()
    with self.assertRaises(urllib.error.URLError):
      opener.open("file:///etc/passwd")
    with self.assertRaises(urllib.error.URLError):
      opener.open("http://token.bb-rbe.amd.com/token")
    handler = helper._NoRedirectHandler()
    with self.assertRaises(urllib.error.HTTPError):
      handler.redirect_request(
          urllib.request.Request("https://token.bb-rbe.amd.com/token"),
          io.BytesIO(),
          302,
          "Found",
          email.message.Message(),
          "http://evil.example.com",
      )

  def test_fetch_token_payload_rejects_oversized_response(self) -> None:
    opener = _FakeOpener(b"{" + b"a" * 100 + b"}")
    with self.assertRaises(ValueError):
      helper.fetch_token_payload(
          "https://token.bb-rbe.amd.com/token",
          opener=opener,
          max_bytes=32,
      )

  def test_fetch_token_payload_rejects_non_dict_json(self) -> None:
    opener = _FakeOpener(b'["not", "an", "object"]')
    with self.assertRaises(ValueError):
      helper.fetch_token_payload(
          "https://token.bb-rbe.amd.com/token",
          opener=opener,
      )

  def test_build_credentials_response_normalizes_expires(self) -> None:
    stderr = io.StringIO()
    resp = helper.build_credentials_response(
        {"token": "abc.def", "expires": "2025-12-03T12:00:00.500+02:00"},
        helper.DEFAULT_TOKEN_URL,
        stderr=stderr,
    )
    self.assertEqual(
        resp,
        {
            "headers": {"Authorization": ["Bearer abc.def"]},
            "expires": "2025-12-03T10:00:00Z",
        },
    )
    self.assertEqual(stderr.getvalue(), "")

  def test_build_credentials_response_omits_bad_expires_with_warning(
      self,
  ) -> None:
    stderr = io.StringIO()
    resp = helper.build_credentials_response(
        {"token": "abc.def", "expires": 1733220000},
        helper.DEFAULT_TOKEN_URL,
        stderr=stderr,
    )
    self.assertEqual(
        resp,
        {"headers": {"Authorization": ["Bearer abc.def"]}},
    )
    self.assertIn("ignoring non-RFC-3339", stderr.getvalue())

  def test_build_credentials_response_rejects_invalid_token(self) -> None:
    for payload in (
        {},
        {"token": ""},
        {"token": 123},
        {"token": "abc\r\nX-Injected: 1"},
    ):
      with self.subTest(payload=payload):
        with self.assertRaises(ValueError):
          helper.build_credentials_response(payload, helper.DEFAULT_TOKEN_URL)


class GetCredentialsCliTest(unittest.TestCase):

  def test_invalid_cli_args(self) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = helper.get_credentials(
        ["bb_rbe_credential_helper.py", "store"],
        io.StringIO('{"uri": "https://cas.bb-rbe.amd.com"}'),
        stdout,
        stderr,
    )
    self.assertEqual(code, 1)
    self.assertIn("usage:", stderr.getvalue())

  def test_invalid_stdin_json(self) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = helper.get_credentials(
        ["bb_rbe_credential_helper.py", "get"],
        io.StringIO("{not-json"),
        stdout,
        stderr,
    )
    self.assertEqual(code, 1)
    self.assertIn("invalid request", stderr.getvalue())

  def test_unsupported_target_uri_returns_empty_json_without_fetching(
      self,
  ) -> None:
    opener = _FakeOpener(b'{"token": "should-not-be-fetched"}')
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = helper.get_credentials(
        ["bb_rbe_credential_helper.py", "get"],
        io.StringIO('{"uri": "http://cas.bb-rbe.amd.com"}'),
        stdout,
        stderr,
        environ={},
        opener=opener,
    )
    self.assertEqual(code, 0)
    self.assertEqual(json.loads(stdout.getvalue()), {})
    self.assertEqual(opener.calls, [])

  def test_rejects_disallowed_token_url_env_override(self) -> None:
    opener = _FakeOpener(b'{"token": "abc"}')
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = helper.get_credentials(
        ["bb_rbe_credential_helper.py", "get"],
        io.StringIO('{"uri": "https://cas.bb-rbe.amd.com"}'),
        stdout,
        stderr,
        environ={"BB_RBE_TOKEN_URL": "http://token.bb-rbe.amd.com/token"},
        opener=opener,
    )
    self.assertEqual(code, 1)
    self.assertIn("unsupported token URL", stderr.getvalue())
    self.assertEqual(opener.calls, [])

  def test_network_error_returns_nonzero(self) -> None:
    opener = _FakeOpener(urllib.error.URLError("connection refused"))
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = helper.get_credentials(
        ["bb_rbe_credential_helper.py", "get"],
        io.StringIO('{"uri": "https://exec.bb-rbe.amd.com"}'),
        stdout,
        stderr,
        environ={},
        opener=opener,
    )
    self.assertEqual(code, 1)
    self.assertIn("failed to fetch token", stderr.getvalue())

  def test_success(self) -> None:
    opener = _FakeOpener(
        b'{"token": "jws-token", "expires": "2025-12-03T10:00:00.123Z"}'
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = helper.get_credentials(
        ["bb_rbe_credential_helper.py", "get"],
        io.StringIO('{"uri": "https://bes.bb-rbe.amd.com/Service"}'),
        stdout,
        stderr,
        environ={},
        opener=opener,
    )
    self.assertEqual(code, 0)
    self.assertEqual(
        json.loads(stdout.getvalue()),
        {
            "headers": {"Authorization": ["Bearer jws-token"]},
            "expires": "2025-12-03T10:00:00Z",
        },
    )
    self.assertEqual(
        opener.calls,
        [(
            "https://token.bb-rbe.amd.com/token",
            helper.REQUEST_TIMEOUT_SECONDS,
        )],
    )


if __name__ == "__main__":
  unittest.main()
