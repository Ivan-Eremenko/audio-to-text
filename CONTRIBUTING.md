# Contributing

Thanks for your interest in AudioToText.

## License for contributions

By submitting a contribution (pull request, patch, or other material), you agree that your contribution is licensed under the same **PolyForm Noncommercial License 1.0.0** that covers this repository (`LICENSE`). Inbound = outbound: patches are accepted under PolyForm-Noncommercial-1.0.0 unless we agree otherwise in writing.

Commercial use of the project (including contributions once merged) still requires a separate permission from the copyright holder — see `NOTICE` and the License section in `README.md`.

## How to contribute

1. Open an issue describing the change if it is non-trivial.
2. Keep PRs focused; prefer small, reviewable diffs.
3. Do not commit secrets, `.env`, real meeting audio/transcripts, or personal data.
4. Do not add files under `datasets/` — that path is gitignored for private local data.
5. Run checks before opening a PR:

```bash
python manage.py check
pytest -q -m "not ml"
```

## Code of conduct

Be respectful. See [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
