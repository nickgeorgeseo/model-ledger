# How to verify the pre-registration

Before the first run of a version, every question and every scoring rule is written to one file,
`preregistration/<version>/canonical.json`, and its SHA-256 is posted publicly somewhere this project does
not control. The runner refuses to start unless that file, rebuilt from the current sources, matches the
recorded posted hash. To check it yourself you need only the file and a SHA-256 tool.

1. **Get the file.** Download `canonical.json` from the site (Downloads, pre-registration) or from the
   repository at the tag: `git show prereg-<version>:preregistration/<version>/canonical.json > canonical.json`.
2. **Hash it.**
   - Linux: `sha256sum canonical.json`
   - macOS: `shasum -a 256 canonical.json`
   - Windows: `certutil -hashfile canonical.json SHA256`
   - Any system with Python: `python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" canonical.json`
3. **Compare.** `preregistration/external/<version>.json` gives the hash and the link (`where`) to the public
   post. Open the post and check that it shows the same 64 characters and is dated before the version's
   first run (the run's `manifest.json` gives `created_utc`).

If the hashes match, the questions and scoring rules used are the ones committed to before any model was
asked. A single changed byte gives a different hash.

## Check the question draw

`canonical.json` also commits to the whole question pool, an exact future drand round, a fallback rule, and
the algorithm (`ledger/draw.py`, by SHA-256) that turns the round into the questions asked. The draw itself is
recorded in `preregistration/draws/<version>.json`. To recompute it:

1. **Get four files** into one empty folder: `canonical.json`, the draw record `<version>.json`, and the two
   tools `draw.py` and `verify_draw.py` (site Downloads, or `ledger/` at the tag).
2. **Install the signature library** in Python 3.11 or newer: `pip install py_ecc` (pure Python; add
   `certifi` if your Python reports certificate errors). The system Python on macOS is older, so use a
   current one (for example from python.org or Homebrew).
3. **Run:**

   ```bash
   python verify_draw.py --canonical canonical.json --draw v1.json --expect-sha256 <posted hash> --online
   ```

   It checks that `canonical.json` is the posted file, that this `draw.py` is the registered algorithm and
   reproduces the registered test vector, that the round used is the committed round (or the committed
   fallback, and then that the committed round is still unpublished), that the round's randomness is the
   SHA-256 of its signature and the BLS signature verifies against the committed drand public key, and
   then recomputes every unit's key and the drawn questions. It prints `OK` and exits 0 only if every check
   passes. Without `--online` it uses the round stored in the record, which the signature check still
   authenticates.
4. **Check the timing:** the script prints the round's scheduled time. Open the public post of the hash and
   check that it is dated before that time. A hash posted after the round proves nothing about the draw.

You do not have to trust the drand relays or this project's servers: a round is accepted only if it verifies
against the public key committed in `canonical.json`. To check that key itself, compare it with the
League of Entropy's published chain info, for example `curl https://api.drand.sh/<chain hash>/info`.

The ranking is simple enough to recompute by hand in any language: for each unit `u` in category `s`,
`key = sha256(bytes.fromhex(randomness) + f"model-ledger/draw/v1\n{version}\n{s}\n{u}".encode())`, sort
each category by key, take the first `select[s]` (all in `canonical.json` → `draw`).

To go further:

```bash
ledger verify-prereg <version> --sources   # every registered file, the tag, the posted hash, the draw, today's code
ledger draw verify <version> --online      # the draw, re-fetching the beacon round from the drand relays
ledger baseline verify --all               # frozen baselines: hashes, sign-offs, floors recomputed from raw outputs
```

Every run record also names the pre-registration's combined hash (METHODOLOGY.md §2).
