# Security and privacy

OpenGaze Desktop processes webcam images of faces. Problems that could expose camera frames,
face or eye images, or recorded gaze data are treated as security issues.

## Reporting

Please do not open a public issue for a security or privacy problem. Use GitHub's private
vulnerability reporting instead: **Security -> Report a vulnerability** on the repository page.

Include what you found, how to reproduce it, and which version or commit you tested.

## Scope

Examples of issues in scope:

- camera frames or face/eye images written to disk or sent over the network without the explicit
  opt-in actions described in the README;
- the camera opening without the user starting diagnostics or a rescan;
- downloaded model files used without SHA-256 verification.
