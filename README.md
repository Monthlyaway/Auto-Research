# Auto Research

Code and reproducibility notes for experiments run on the research server.

Push approved research code to GitLab `main`. Changes on that branch are
automatically mirrored to the private GitHub repository.

## Repository sync

On `5090-edge-11`, work in `~/ycy/auto-research`. Commit changes on
`main` and run `git push origin main`.

The Mac LaunchAgent `local.auto-research.sync-main` checks every two
minutes while the Mac is awake, logged in, and connected. It runs a copy
of `scripts/mirror-main` installed at `~/.local/bin/auto-research-sync`.
When GitLab's `main` changes, the server creates a bundle and the Mac
passes it to Cloud Cone Relay. The Relay pushes to GitHub and verifies
the resulting commit. Pushes use Git's normal fast-forward rules.

The Mac log is `~/Library/Logs/Auto Research/sync-main.log`.
