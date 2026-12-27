# Reporting a security issue

The current development branch is the review target. Version 0.1.0 is
pre-release software. There is no long-term support commitment.

Use the repository's **Security → Report a vulnerability** form when available.
If it is unavailable, contact a maintainer privately through a verified
public profile. If neither route exists, request a private contact channel
in a public issue without revealing the vulnerability.

Include the revision, OS, minimal synthetic reproduction, affected boundary
and impact. Do not submit credentials or real user files. In particular,
keep the following private. Prompts, model paths, generated media, source images and generation metadata.

Maintainers should reproduce in isolation, review downstream exposure,
prepare a regression test and coordinate a fix before publishing details.
Before hosting a release, enable private reporting and verify the contact route.

## Pillow advisory under review

The baseline UI uses PySide6. The optional inference stack and the image tests
also use Pillow. The upstream [ImageMath advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9)
affects the available 13.0.0 build. The application's image loaders reject
signed 32-bit inputs before conversion and use no ImageMath division or modulo.
This reduces exposure in the application's own code. It does not patch Pillow
or establish safety for other code using the same environment. Use a dedicated
environment and trusted input files. The dependency audit continues to report
the advisory until a fixed package is available and installed.
