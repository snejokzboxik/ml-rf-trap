"""Recover the recorded campaign start for timing checks."""
from common import BASE, ROOT, Path, json

def start_epoch(summary_path=None,git_config=None):
    """Use persisted initial time: git push may atomically rewrite .git/config."""
    summary_path=Path(summary_path) if summary_path is not None else BASE/'environment/execution_summary.json'
    git_config=Path(git_config) if git_config is not None else ROOT/'.git/config'
    if summary_path.exists():
        saved=json.loads(summary_path.read_text()).get('clone_time_epoch')
        if saved is not None: return float(saved)
    if git_config.exists():
        st=git_config.stat(); return getattr(st,'st_birthtime',st.st_ctime)
    return None
