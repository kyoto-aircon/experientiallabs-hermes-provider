# Sibling media backends

Three standalone Hermes plugins that put the Experiential Labs gateway behind
Hermes' **image generation**, **TTS** and **STT** seams, using the same
`EXPLABS_API_KEY` as the chat provider in the repository root.

| Directory | Registers | Seam | Config key |
| --- | --- | --- | --- |
| `image-gen-experientiallabs` | `ExperientialLabsImageProvider` | `ctx.register_image_gen_provider` | `image_gen.provider: experientiallabs` |
| `tts-experientiallabs` | `ExperientialLabsTTSProvider` | `ctx.register_tts_provider` | `tts.provider: experientiallabs` |
| `stt-experientiallabs` | `ExperientialLabsTranscriptionProvider` | `ctx.register_transcription_provider` | `stt.provider: experientiallabs` |

Each is its own plugin (`kind: backend`) with its own `plugin.yaml`; none of
them import the chat provider, so they install independently.

## What they service

- **Image** — OpenAI Images shape: `POST /v1/images/generations` and
  `POST /v1/images/edits` (multipart `image`, optional `mask`). Model list comes
  from the keyless public catalog rows whose `output_modalities` include
  `image`, with a curated fallback when the gateway is unreachable.
- **TTS** — `POST /v1/audio/speech`, `response_format` derived from Hermes'
  requested output format, `speed` clamped to `[0.25, 4.0]`, pass-through
  `instructions` for `gpt-4o-mini-tts`.
- **STT** — `POST /v1/audio/transcriptions` (multipart), non-streaming;
  `streaming_capable` is False.

All three decide availability from the key alone (`is_available()`), so they
show up in `hermes tools` and the setup pickers only when a key exists.

## Install

They live outside the chat provider's package, so install each one you want:

```
cp -r media/image-gen-experientiallabs  ~/.hermes/plugins/
cp -r media/tts-experientiallabs        ~/.hermes/plugins/
cp -r media/stt-experientiallabs        ~/.hermes/plugins/
hermes plugins doctor ~/.hermes/plugins/tts-experientiallabs
```

Then select it:

```
hermes tools image_gen   # provider: experientiallabs
hermes tools tts         # provider: experientiallabs
hermes tools stt         # provider: experientiallabs
```

## Environment

- `EXPLABS_API_KEY` — shared with the chat provider (primary).
- `EXPERIENTIALLABS_API_KEY` — fallback.
- `EXPLABS_BASE_URL` — defaults to `https://api.experientiallabs.ai/v1`.
- Overrides: `image_gen.experientiallabs.model` / `.size` (and `EXPLABS_IMAGE_MODEL`,
  `EXPLABS_IMAGE_SIZE`), `tts.experientiallabs.{model,voice}`,
  `stt.experientiallabs.model`.

Keys are resolved per call through Hermes' own secret routes (env, `.env`,
profile scope, credential pool) — nothing is read at import time and nothing is
stored by these plugins.

## Tests

`tests/test_media_backends.py` in the repository root loads each module from
this directory through a stub `PluginContext` and asserts the registrations,
the env-var literals, availability gating and the offline catalog fallbacks.
