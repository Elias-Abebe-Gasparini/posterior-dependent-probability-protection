"""Run the locked verifier while reading each compressed NumPy array only once."""
from numpy.lib.npyio import NpzFile
from verify_results import main

if __name__ == "__main__":
    # The verifier only reads these arrays. Keeping one view per file member avoids
    # inflating the entire training matrix again for each selected history row.
    original = NpzFile.__getitem__
    def cached_member(archive, key):
        members = vars(archive).setdefault("_verification_read_cache", {})
        if key not in members:
            members[key] = original(archive, key)
        return members[key]

    NpzFile.__getitem__ = cached_member
    try:
        main()
    finally:
        NpzFile.__getitem__ = original

