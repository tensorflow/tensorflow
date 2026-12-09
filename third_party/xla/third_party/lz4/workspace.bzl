"""Loads the LZ4 library (WORKSPACE builds only; bzlmod builds use the BCR module)."""

load("//third_party:repo.bzl", "tf_http_archive", "tf_mirror_urls")

_LZ4_VERSION = "1.10.0"

# curl -L https://github.com/lz4/lz4/releases/download/v<_LZ4_VERSION>/lz4-<_LZ4_VERSION>.tar.gz | shasum -a 256
_LZ4_SHA256 = "537512904744b35e232912055ccf8ec66d768639ff3abe5788d90d792ec5f48b"

def repo():
    tf_http_archive(
        name = "lz4",
        strip_prefix = "lz4-%s" % _LZ4_VERSION,
        sha256 = _LZ4_SHA256,
        urls = tf_mirror_urls(
            "https://github.com/lz4/lz4/releases/download/v%s/lz4-%s.tar.gz" %
            (_LZ4_VERSION, _LZ4_VERSION),
        ),
        build_file = str(Label("//third_party/lz4:lz4.BUILD")),
    )
