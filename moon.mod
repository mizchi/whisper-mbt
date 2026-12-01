name = "mizchi/whisper"

version = "0.3.2"

readme = "README.md"

repository = "https://github.com/mizchi/whisper-mbt"

license = "MIT"

keywords = [ "whisper", "speech-to-text", "native", "ffi" ]

description = "MoonBit native bindings for whisper.cpp speech-to-text inference"

source = "src"

preferred_target = "native"

supported_targets = "native"

options(
  "--moonbit-unstable-prebuild": "scripts/native-link.mbtx",
)
