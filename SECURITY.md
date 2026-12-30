# Security policy

This repository is Youssef Ahmed's personal project. It is public so it can be read, not so it can be
changed: the code belongs to its author, and no modification is accepted without his explicit approval.

## Who can change this code

- `main` is protected: force pushes are rejected, the branch cannot be deleted, and a pull request needs
  one approving review before it can merge.
- The only account with write access is the owner. Nobody else can push, merge, or rewrite history.
- Issues and pull requests from outside are welcome as *reports*. Opening one grants no permission to
  change the repository, and nothing from a fork is merged without the owner's review.

## Reporting a vulnerability

Use the repository's **Security** tab -> **Report a vulnerability** to open a private advisory. Please
include the affected endpoint or file, and the steps that reproduce the problem. Public issues are fine
for ordinary bugs; keep anything exploitable in the private advisory.

## Secrets

No credentials live in this repository. Anything that looks like one is a documented development
placeholder: the JWT signing key in `appsettings.json` is a sample and the application refuses to start
in the `Production` environment while it is still the placeholder.

## Scope

This is a learning project with no bug bounty and no response-time guarantee, but reports are read and
answered.
