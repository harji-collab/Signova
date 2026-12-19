# Sign asset library

SIGNOVA does **not** ship sign videos and never generates sign animations. Add assets you own or
are licensed to use (e.g. videos recorded by a consenting ISL signer, or openly licensed material
whose license permits this use), then list them in `manifest.json`:

```json
{
  "assets": [
    {
      "gloss": "HELLO",
      "path": "videos/hello_signer01.webm",
      "asset_type": "video",
      "source": "Recorded by <signer> for SIGNOVA, 2026-12-20",
      "license": "CC-BY-4.0 (signer consent on file)",
      "attribution": "<signer name>",
      "duration_ms": 1400,
      "validation_status": "validated",
      "validated_by": "<qualified ISL signer>",
      "notes": ""
    }
  ]
}
```

Supported files: `.mp4 .webm` (video), `.gif .webp` (animation), `.png .jpg` (image).
After editing, restart the backend or call `POST /api/sign-assets/sync`. Assets can also be uploaded
with `POST /api/sign-assets` (stored in `uploads/`, git-ignored) and validated with
`POST /api/sign-assets/{id}/validation`. Only `validated` assets are ever played as signs.
