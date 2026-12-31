# miniaudio (vendored)

- Upstream: https://github.com/mackron/miniaudio, tag 0.11.23 (public domain or MIT-0, see LICENSE).
- Archive SHA-512 (the tag's .tar.gz):
  b12566432e0167082dd9ad5b5c5fc3d80a80c7803016a59c670f5fb3436c2db8b16411e3f10571eafbf6791c53b761c3deeabb22b6329f80bbe891c760365c3c
  (the same as the vcpkg port).
- Files: miniaudio.h and LICENSE, unchanged. The implementation is compiled in src/core/audio_player.cpp
  only, without its decoders, encoders, engine, node graph, resource manager and generators.
