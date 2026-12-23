# Security

WorldBolt is a research workshop run by one user on their own machine. Its security-relevant
architecture, and what has not been done, are described in
[`software_development_file/regulatory/IEC_81001/Cybersecurity_SAD.md`](software_development_file/regulatory/IEC_81001/Cybersecurity_SAD.md).

## Reporting a vulnerability

Please report it privately through the repository's
[security advisories](https://github.com/ambroise-leclerc/WorldBolt/security/advisories/new), not
in a public issue. Say what you observed, how to reproduce it and with which commit.

There is no supported release yet: a fix goes to the default branch. No response time is promised.

## What to know before running it

- The page (`worldbolt --ui`) is served on the loopback address without authentication. Any
  program or user on the same machine can connect to it while it runs.
- A recording (`.wbrec`) is read as untrusted input, but the reader has not been fuzzed.
- A recording of real data is as sensitive as its source. The workshop does not encrypt or
  de-identify anything.
