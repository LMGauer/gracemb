"""Package-wide paths: the user cache directory, created on import."""

import os

from platformdirs import user_cache_dir

cache_dir = user_cache_dir(appname="gracemb", appauthor="LMGauer", ensure_exists=True)
os.makedirs(cache_dir, exist_ok=True)
