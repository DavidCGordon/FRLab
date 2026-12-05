"""Release tooling: CI's branch-policy check, and what CD does on each push.

The rules this package implements are specified in
``docs/Branch and Release Policy.md``. The modules hold the logic that can be
wrong in subtle ways (versions, a sync's steps, the branch-start rule, release
notes), written against plain git so it can be tested on throwaway
repositories; ``flows`` connects them to GitHub.
"""
