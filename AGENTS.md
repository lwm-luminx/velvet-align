# Working on velvet-align

## Only ship pushed code

Don't ship code that isn't at least committed and pushed to GitHub. This applies to people and to every coding agent (Claude, Codex and others). Shipping means a deploy, a store, TestFlight or Play upload, or any other release that leaves your machine.

Before you ship:

1. Commit everything the build uses, including patches, generated files and submodule changes. `git status --short` must print nothing.
2. Push it. `git fetch origin && git branch -r --contains HEAD` must list a branch on `origin`. Check each submodule the same way.
3. Build from that commit, and record its full Git SHA in the release notes, deploy message or pull request.

Pushed to a branch is the minimum. It doesn't replace this repository's review, merge or release rules. Never commit a secret to meet this rule: keep it in the secret store and commit only its name.

If something live isn't on GitHub, push the exact code to a branch before you ship over it.
