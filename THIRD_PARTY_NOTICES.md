# Third-party notices

Application source code is MIT licensed. Model weights are not bundled and keep
their own licenses. The model manager presents the upstream license before any
download.

Production audio processing expects an LGPL-compatible FFmpeg build. A release
must include FFmpeg's exact version, configuration flags, source offer/link, and
LGPL notice in its packaged notices.

Default optional models include Qwen3-TTS, Qwen3-Embedding, MiniMax-Music3
community MLX weights, Stable Audio 3 Small, Whisper large-v3-turbo, and ECAPA.
Users must review each upstream model card and license independently.

Stable Audio 3's application runtime is downloaded from Stability AI's pinned
Git revision and is MIT licensed. Stable Audio model weights are downloaded
separately under the Stability AI Community License. The portable ECAPA ONNX
package retains the upstream SpeechBrain Apache-2.0 license and notice.

The macOS build includes the MIT-licensed `mlx-serve` 26.8.10 runtime and its
bundled MLX, llama.cpp, WebP, JACCL, and related native libraries. The complete
upstream LICENSE, NOTICE, and Apache-2.0 license text are packaged beside the
runtime. MiniMax Music3 weights are downloaded separately and remain under the
MiniMax-Music3 Community License.

The packaged Python service includes ONNX Runtime (MIT), SciPy (BSD-3-Clause),
python-soundfile (BSD-3-Clause), and their transitive dependencies. The bundled
`uv` executable is distributed under its upstream MIT OR Apache-2.0 terms.
